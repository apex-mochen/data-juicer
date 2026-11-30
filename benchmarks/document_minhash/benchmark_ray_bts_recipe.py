"""Replay the public Ray BTS MinHash recipe with automatically assigned UIDs."""

import argparse
import hashlib
import json
import os
import random
import re
import runpy
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest


SPILL_MARKER = "Ray recipe object-store counters = "
CHECKPOINT_MARKER = "Ray recipe UID checkpoint = "


def document_lines(rows):
    return [json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows]


def checksum(lines):
    result = hashlib.sha256()
    for line in lines:
        result.update(line.encode("utf-8"))
    return result.hexdigest()


def write_input(reference, destination, copies, empty_count, attachment_bytes):
    originals = [json.loads(line) for line in reference.read_text(encoding="utf-8").splitlines()]
    empty = {"id": "__minhash_empty_control__", "domain": "fixture", "text": ""}
    expected = originals + [empty]
    assert len({row["id"] for row in expected}) == len(expected)
    if attachment_bytes:
        for row in expected:
            row["attachment"] = hashlib.shake_256(row["id"].encode("utf-8")).hexdigest(attachment_bytes // 2)
    rows = originals * copies + [empty] * empty_count
    random.Random(42).shuffle(rows)
    pq.write_table(pa.Table.from_pylist(rows), destination, row_group_size=1024)
    return len(rows), sorted(document_lines(expected))


def worker(recipe, object_store_mib, spill_stats, checkpoint_stats=False):
    import ray

    context = ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=object_store_mib << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        checkpoints = []
        if checkpoint_stats:
            read_parquet = ray.data.read_parquet

            def observe_checkpoint(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and ".tmp" in Path(path).parts:
                    files = list(Path(path).rglob("*.parquet"))
                    metadata = [pq.ParquetFile(file).metadata for file in files]
                    group_rows = [file.row_group(i).num_rows for file in metadata for i in range(file.num_row_groups)]
                    checkpoints.append(
                        {
                            "files": len(files),
                            "bytes": sum(file.stat().st_size for file in files),
                            "row_groups": len(group_rows),
                            "median_rows_per_group": median(group_rows) if group_rows else 0,
                            "max_rows_per_group": max(group_rows, default=0),
                        }
                    )
                return read_parquet(path, *args, **kwargs)

            ray.data.read_parquet = observe_checkpoint
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        runpy.run_path(sys.argv[0], run_name="__main__")
        if checkpoint_stats:
            if len(checkpoints) != 1 or checkpoints[0]["files"] == 0:
                raise RuntimeError(f"Expected one completed UID checkpoint, saw {checkpoints}")
            print(CHECKPOINT_MARKER + json.dumps(checkpoints[0]), flush=True)
        if spill_stats:
            from ray._private.internal_api import get_memory_info_reply, get_state_from_address

            state = get_state_from_address(context.address_info["gcs_address"])
            stats = get_memory_info_reply(state).store_stats
            counters = {"spilled_bytes": stats.spilled_bytes_total, "restored_bytes": stats.restored_bytes_total}
            print(SPILL_MARKER + json.dumps(counters), flush=True)
    finally:
        ray.shutdown()


def run(args, checkout, job, source, expected):
    job.mkdir()
    destination = job / "retained.parquet"
    recipe = job / "recipe.yaml"
    operator = {
        "tokenization": args.tokenization,
        "window_size": 10,
        "num_permutations": 128,
        "jaccard_threshold": 0.7,
        "union_find_parallel_num": 4,
    }
    if args.band_layout is not None:
        bands, rows_per_band = args.band_layout
        operator.update(num_bands=bands, num_rows_per_band=rows_per_band, num_permutations=bands * rows_per_band)
    recipe.write_text(
        json.dumps(
            {
                "project_name": "minhash-band-columns-recipe",
                "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
                "export_path": destination.as_posix(),
                "export_type": "parquet",
                "executor_type": "ray",
                "ray_address": "auto",
                "work_dir": (job / "work").as_posix(),
                "job_id": job.name,
                "override_num_blocks": args.read_blocks,
                "open_tracer": False,
                "auto_op_parallelism": False,
                "process": [{"ray_bts_minhash_deduplicator": operator}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "RAY_TMPDIR": str(job),
        "RAY_DEDUP_LOGS": "0",
        "PYTHONUTF8": "1",
    }
    command = [sys.executable, __file__, "--worker", str(recipe), "--object-store-mib", str(args.object_store_mib)]
    if args.spill_stats:
        command.append("--spill-stats")
    if getattr(args, "checkpoint_stats", False):
        command.append("--checkpoint-stats")
    log = job / "recipe.log"
    peak = 0
    failed_samples = 0
    with log.open("wb") as out:
        started = perf_counter()
        child = subprocess.Popen(command, env=env, cwd=checkout, stdout=out, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                total = 0
                for member in [process, *process.children(recursive=True)]:
                    try:
                        total += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, total)
            except (psutil.Error, OSError):
                failed_samples += 1
            sleep(0.05)
        elapsed = perf_counter() - started
        if child.returncode:
            raise RuntimeError(f"{job.name} failed with {child.returncode}. See {log}.")
    raw_rows = document_lines(pq.read_table(destination).to_pylist())
    sorted_rows = sorted(raw_rows)
    if expected is not None and sorted_rows != expected:
        raise RuntimeError(f"Output differs from the exact-copy oracle. See {log}.")
    messages = log.read_text(encoding="utf-8", errors="replace")
    timing = re.search(r"MinHash time = ([\d.]+)", messages)
    if timing is None:
        raise RuntimeError(f"Missing MinHash stage timing. See {log}.")
    result = {
        "seconds": elapsed,
        "minhash_seconds": float(timing[1]),
        "peak_rss_mib": peak / 2**20,
        "missed_samples": failed_samples,
        "retained_rows": len(raw_rows),
        "retained_multiset_sha256": checksum(sorted_rows),
        "retained_in_read_order_sha256": checksum(raw_rows),
    }
    if args.spill_stats:
        statistics = next((s.split(SPILL_MARKER, 1)[1] for s in messages.splitlines() if SPILL_MARKER in s), None)
        if statistics is None:
            raise RuntimeError(f"Missing Ray object-store counters. See {log}.")
        result["object_store"] = json.loads(statistics)
    if getattr(args, "checkpoint_stats", False):
        statistics = next(
            (s.split(CHECKPOINT_MARKER, 1)[1] for s in messages.splitlines() if CHECKPOINT_MARKER in s), None
        )
        if statistics is None:
            raise RuntimeError(f"Missing UID checkpoint statistics. See {log}.")
        result["checkpoint"] = json.loads(statistics)
    return result


def main(args):
    args.output.mkdir(parents=True)
    if args.input is None:
        source = args.output / "input.parquet"
        row_count, expected = write_input(args.reference, source, args.copies, args.empty_rows, args.attachment_bytes)
    else:
        source = args.input
        row_count = pq.ParquetFile(source).metadata.num_rows
        expected = None
    arms = {"before": args.before, "after": args.after}
    report = {
        "input_sha256": digest(source)["sha256"],
        "input_rows": row_count,
        "read_blocks": args.read_blocks,
        "tokenization": args.tokenization,
        "object_store_mib": args.object_store_mib,
        "band_layout": args.band_layout,
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in arms.items()
        },
        "runs": {name: [] for name in arms},
    }
    if expected is not None:
        report.update(
            reference_sha256=digest(args.reference)["sha256"],
            copies_per_document=args.copies,
            empty_rows=args.empty_rows,
            expected_rows=len(expected),
            expected_multiset_sha256=checksum(expected),
            attachment_bytes=args.attachment_bytes,
        )
    baseline = None
    for pair in range(args.pairs):
        for name in arms if pair % 2 == 0 else reversed(arms):
            result = run(args, arms[name], args.output / f"{pair}-{name}", source, expected)
            if args.input is not None:
                identity = (result["retained_rows"], result["retained_multiset_sha256"])
                if baseline is None:
                    baseline = identity
                if identity != baseline:
                    raise RuntimeError(
                        f"Complete exported record multiset differs from the first baseline: {pair}-{name}"
                    )
            report["runs"][name].append(result)
            print(pair, name, json.dumps(result), flush=True)
    report["medians"] = {
        name: {key: median(result[key] for result in runs) for key in ("seconds", "minhash_seconds", "peak_rss_mib")}
        for name, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "worker"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--reference",
        type=lambda path: Path(path).resolve(),
        help="JSONL of unique originals for the exact-copy workload",
    )
    source.add_argument(
        "--input",
        type=lambda path: Path(path).resolve(),
        help="existing Parquet for a full-record comparison against baseline",
    )
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--empty-rows", type=int, default=999)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--read-blocks", type=int, default=16)
    parser.add_argument("--tokenization", choices=("character", "space", "punctuation"), default="character")
    parser.add_argument("--object-store-mib", type=int, default=256)
    parser.add_argument("--band-layout", type=int, nargs=2, metavar=("BANDS", "ROWS_PER_BAND"))
    parser.add_argument("--attachment-bytes", type=int, default=0, help="attach a fixed-width ASCII field")
    parser.add_argument("--spill-stats", action="store_true", help="record Ray's spill and restore counters")
    parser.add_argument(
        "--checkpoint-stats", action="store_true", help="record the temporary UID checkpoint file count and size"
    )
    parser.add_argument("--extra-pythonpath", type=lambda path: Path(path).resolve(), action="append", default=[])
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.object_store_mib, args.spill_stats, args.checkpoint_stats)
    else:
        if any(getattr(args, name) is None for name in ("before", "after", "output")) or not (
            args.reference or args.input
        ):
            parser.error("provide --before, --after, --output and one of --reference or --input")
        if min(args.copies, args.empty_rows, args.pairs, args.read_blocks, args.object_store_mib) < 1:
            parser.error("numeric arguments must be positive")
        if args.band_layout is not None and min(args.band_layout) < 1:
            parser.error("band layout entries must be positive")
        if args.attachment_bytes < 0 or args.attachment_bytes % 2:
            parser.error("--attachment-bytes must be a nonnegative even integer")
        main(args)
