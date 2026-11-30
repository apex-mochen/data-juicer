"""Measure selection on a prehashed fixture with a controlled number of collisions."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from os import getpid
from pathlib import Path
from statistics import median
from time import sleep, time_ns

import psutil


def run_worker(args):
    sys.path.insert(0, str(args.checkout))
    import numpy as np
    import pyarrow as pa
    from datasets import Dataset
    from loguru import logger

    from data_juicer.core.data.dj_dataset import NestedDataset
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
        DocumentMinhashDeduplicator,
        DocumentMinhashDeduplicatorWithUid,
    )
    from data_juicer.utils.constant import HashKeys

    ids = np.arange(args.rows, dtype="<i8")
    keys = ids.copy()
    first = np.arange(args.collisions) * (args.rows // args.collisions)
    second = first + 1
    keys[second] = keys[first]
    offsets = np.arange(args.rows + 1, dtype="<i4")
    band_offsets = offsets * keys.dtype.itemsize
    bands = pa.Array.from_buffers(pa.binary(), args.rows, [None, pa.py_buffer(band_offsets), pa.py_buffer(keys)])
    signatures = pa.ListArray.from_arrays(pa.array(offsets), bands)
    columns = {"id": pa.array(ids), HashKeys.minhash: signatures}
    if args.variant == "uid":
        columns[HashKeys.uid] = pa.array((1 << 62) + (args.rows - 1 - ids) * 131071)
    source = NestedDataset(Dataset(pa.table(columns)))
    operator_type = DocumentMinhashDeduplicatorWithUid if args.variant == "uid" else DocumentMinhashDeduplicator
    operator = operator_type(num_permutations=1, num_bands=1, num_rows_per_band=1)

    phase = {}

    def capture(message):
        if "clusters that includes multiple" in message.record["message"]:
            phase["selection_started_ns"] = time_ns()

    logger.remove()
    logger.add(capture, level="INFO")
    retained, trace = operator.process(source, show_num=args.trace_limit)
    phase["selection_finished_ns"] = time_ns()

    actual = np.asarray(retained["id"][:], dtype="<i8")
    representative, duplicate = (second, first) if args.variant == "uid" else (first, second)
    keep = np.ones(args.rows, dtype=bool)
    keep[duplicate] = False
    expected = ids[keep]
    if not np.array_equal(actual, expected):
        raise AssertionError("Retained rows disagree with the sparse-collision oracle")
    count = min(args.trace_limit, args.collisions)
    expected_pairs = np.column_stack((representative[:count], duplicate[:count])).tolist()
    pairs = [[row["id"] for row in group] for group in trace.values()]
    if pairs != expected_pairs:
        raise AssertionError("Trace pairs disagree with the sparse-collision oracle")
    args.worker_output.write_text(
        json.dumps(
            {
                **phase,
                "worker_pid": getpid(),
                "retained_rows": len(actual),
                "retained_id_sha256": sha256(actual.tobytes()).hexdigest(),
                "trace_pairs": pairs,
            }
        ),
        encoding="utf-8",
    )


def measure(args, checkout, target):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--checkout",
        str(checkout),
        "--worker-output",
        str(target),
        "--rows",
        str(args.rows),
        "--collisions",
        str(args.collisions),
        "--variant",
        args.variant,
        "--trace-limit",
        str(args.trace_limit),
    ]
    samples = []
    log = target.with_suffix(".log")
    with log.open("wb") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=checkout)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            resident = {}
            try:
                for member in (process, *process.children(recursive=True)):
                    try:
                        resident[member.pid] = member.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
            samples.append((time_ns(), resident))
            sleep(0.01)
    if child.returncode:
        raise RuntimeError(f"Probe failed. See {log}.")
    result = json.loads(target.read_text(encoding="utf-8"))
    worker_pid = result.pop("worker_pid")
    started = result.pop("selection_started_ns")
    finished = result.pop("selection_finished_ns")
    rss_values = [
        resident[worker_pid]
        for timestamp, resident in samples
        if started <= timestamp <= finished and worker_pid in resident
    ]
    if not rss_values:
        raise RuntimeError(f"Missing RSS samples for the Python worker. See {log}.")
    result.update(selection_seconds=(finished - started) / 1e9, selection_peak_rss_mib=max(rss_values) / 2**20)
    return result


def main(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    runs = {arm: [] for arm in checkouts}
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            result = measure(args, checkouts[arm], args.output / f"pair-{pair}-{arm}.json")
            runs[arm].append(result)
            print(pair, arm, result["selection_seconds"], result["selection_peak_rss_mib"], flush=True)
    baseline = runs["before"][0]
    for arm in runs.values():
        for run in arm:
            for key in ("retained_rows", "retained_id_sha256", "trace_pairs"):
                if run[key] != baseline[key]:
                    raise AssertionError(f"Probe outputs disagree for {key}")
    report = {
        "rows": args.rows,
        "collisions": args.collisions,
        "variant": args.variant,
        "trace_limit": args.trace_limit,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": runs,
        "medians": {
            arm: {
                metric: median(result[metric] for result in entries)
                for metric in ("selection_seconds", "selection_peak_rss_mib")
            }
            for arm, entries in runs.items()
        },
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "checkout", "worker-output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    parser.add_argument("--rows", type=int, default=1048576)
    parser.add_argument("--collisions", type=int, default=8192)
    parser.add_argument("--trace-limit", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--variant", choices=("uid", "positional"), default="uid")
    args = parser.parse_args()
    if not 1 <= args.collisions <= args.rows // 2 or args.trace_limit < 0 or args.pairs < 1:
        parser.error(
            "Use a positive collision count no greater than half the rows, a nonnegative trace limit, and positive pairs"
        )
    if args.worker_output:
        if not args.checkout:
            parser.error("Worker mode requires --checkout")
        run_worker(args)
    elif not (args.before and args.after and args.output):
        parser.error("Provide --before, --after and --output")
    else:
        main(args)
