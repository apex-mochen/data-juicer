"""Compare Ray BTS CPU MinHash sessions with stable input UIDs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest


def worker(args):
    import ray

    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        RayBTSMinhashDeduplicatorWithUid,
    )

    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=256 << 20, logging_level="ERROR")
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        operator = RayBTSMinhashDeduplicatorWithUid(
            tokenization="character",
            window_size=10,
            num_permutations=128,
            jaccard_threshold=0.7,
            union_find_parallel_num=2,
            minhash_batch_size=256,
            work_dir=str(args.output.parent),
        )
        source = ray.data.read_parquet(args.input.as_posix())
        result = operator.run(source)
        rows = result.take_all()
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=out)
    finally:
        ray.shutdown()


def run(args, checkout, source, output):
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "RAY_DEDUP_LOGS": "0",
        "RAY_TMPDIR": str(output.parent),
    }
    argv = [sys.executable, __file__, "--worker", "--input", str(source), "--output", str(output)]
    log_path = output.with_suffix(".log")
    peak = 0
    misses = 0
    with log_path.open("wb") as stderr:
        started = perf_counter()
        child = subprocess.Popen(argv, env=env, cwd=checkout, stdout=stderr, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                samples = [process, *process.children(recursive=True)]
                total = 0
                for member in samples:
                    try:
                        total += member.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak = max(peak, total)
            except (psutil.Error, OSError):
                misses += 1
            sleep(0.05)
        elapsed = perf_counter() - started
        if child.returncode:
            raise RuntimeError(f"Ray worker failed. See {log_path}")
    log = log_path.read_text(encoding="utf-8", errors="replace")
    minhash = next(float(line.split("MinHash time = ")[1]) for line in log.splitlines() if "MinHash time = " in line)
    return {
        "seconds": elapsed,
        "minhash_seconds": minhash,
        "peak_rss_mib": peak / 2**20,
        "missed_samples": misses,
        "output": digest(output),
    }


def main(args):
    args.output.mkdir(parents=True)
    source = pq.read_table(args.input)
    source = source.append_column("__dj__uid", pa.array(range(len(source)), type=pa.int64()))
    input_path = args.output / "input.parquet"
    pq.write_table(source, input_path, row_group_size=256)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "input_rows": len(source),
        "source_sha256": digest(args.input)["sha256"],
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            folder = args.output / f"arm-{pair}-{arm}"
            folder.mkdir()
            result = run(args, checkouts[arm], input_path, folder / "retained.jsonl")
            if expected is None:
                expected = result["output"]
            assert result["output"] == expected, (pair, arm)
            report["runs"][arm].append(result)
            print(pair, arm, json.dumps(result), flush=True)
    report["medians"] = {
        arm: {key: median(run[key] for run in runs) for key in ("seconds", "minhash_seconds", "peak_rss_mib")}
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--worker", action="store_true")
    options = parser.parse_args()
    worker(options) if options.worker else main(options)
