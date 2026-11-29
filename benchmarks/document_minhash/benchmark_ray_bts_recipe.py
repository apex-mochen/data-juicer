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


def document_lines(rows):
    return [json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows]


def checksum(lines):
    result = hashlib.sha256()
    for line in lines:
        result.update(line.encode("utf-8"))
    return result.hexdigest()


def write_input(reference, destination, copies, empty_count):
    originals = [json.loads(line) for line in reference.read_text(encoding="utf-8").splitlines()]
    empty = {"id": "__minhash_empty_control__", "domain": "fixture", "text": ""}
    assert len({row["id"] for row in originals + [empty]}) == len(originals) + 1
    rows = originals * copies + [empty] * empty_count
    random.Random(42).shuffle(rows)
    pq.write_table(pa.Table.from_pylist(rows), destination, row_group_size=1024)
    return len(rows), sorted(document_lines(originals + [empty]))


def worker(recipe, object_store_mib):
    import ray

    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=object_store_mib << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        ray.shutdown()


def run(args, checkout, job, source, expected):
    job.mkdir()
    destination = job / "retained.parquet"
    recipe = job / "recipe.yaml"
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
                "process": [
                    {
                        "ray_bts_minhash_deduplicator": {
                            "tokenization": "character",
                            "window_size": 10,
                            "num_permutations": 128,
                            "jaccard_threshold": 0.7,
                            "union_find_parallel_num": 4,
                        }
                    }
                ],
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
    if sorted(raw_rows) != expected:
        raise RuntimeError(f"Output differs from the exact-copy oracle. See {log}.")
    timing = re.search(r"MinHash time = ([\d.]+)", log.read_text(encoding="utf-8", errors="replace"))
    if timing is None:
        raise RuntimeError(f"Missing MinHash stage timing. See {log}.")
    return {
        "seconds": elapsed,
        "minhash_seconds": float(timing[1]),
        "peak_rss_mib": peak / 2**20,
        "missed_samples": failed_samples,
        "retained_rows": len(raw_rows),
        "retained_multiset_sha256": checksum(sorted(raw_rows)),
        "retained_in_read_order_sha256": checksum(raw_rows),
    }


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    row_count, expected = write_input(args.reference, source, args.copies, args.empty_rows)
    arms = {"before": args.before, "after": args.after}
    report = {
        "reference_sha256": digest(args.reference)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "input_rows": row_count,
        "copies_per_document": args.copies,
        "empty_rows": args.empty_rows,
        "expected_rows": len(expected),
        "expected_multiset_sha256": checksum(expected),
        "read_blocks": args.read_blocks,
        "object_store_mib": args.object_store_mib,
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in arms.items()
        },
        "runs": {name: [] for name in arms},
    }
    for pair in range(args.pairs):
        for name in arms if pair % 2 == 0 else reversed(arms):
            result = run(args, arms[name], args.output / f"{pair}-{name}", source, expected)
            report["runs"][name].append(result)
            print(pair, name, json.dumps(result), flush=True)
    report["medians"] = {
        name: {key: median(result[key] for result in runs) for key in ("seconds", "minhash_seconds", "peak_rss_mib")}
        for name, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "reference", "output", "worker"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--empty-rows", type=int, default=999)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--read-blocks", type=int, default=16)
    parser.add_argument("--object-store-mib", type=int, default=256)
    parser.add_argument("--extra-pythonpath", type=lambda path: Path(path).resolve(), action="append", default=[])
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.object_store_mib)
    else:
        if any(getattr(args, name) is None for name in ("before", "after", "reference", "output")):
            parser.error("provide --before, --after, --reference and --output")
        if min(args.copies, args.empty_rows, args.pairs, args.read_blocks, args.object_store_mib) < 1:
            parser.error("numeric arguments must be positive")
        main(args)
