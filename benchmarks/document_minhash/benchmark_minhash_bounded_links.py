"""Measure dense MinHash collisions using the same prepared Parquet reader cache."""

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_multilingual import digest, run


def cached_arrow_files(directory):
    return {
        path.relative_to(directory).as_posix(): [path.stat().st_size, path.stat().st_mtime_ns]
        for path in directory.rglob("*.arrow")
    }


def benchmark(args):
    cache = cached_arrow_files(args.reader_cache)
    if not cache:
        raise ValueError("Use the reader-cache directory from a completed run on the same Parquet input.")
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    if args.row_scan is not None:
        checkouts["row_scan"] = args.row_scan
    rows = pq.ParquetFile(args.input).metadata.num_rows
    report = {
        "input_rows": rows,
        "input_sha256": digest(args.input)["sha256"],
        "workers": args.workers,
        "trace_budget": args.trace_num,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            job = args.output / f"pair-{pair}-{arm}"
            result = run(
                checkouts[arm],
                args.input,
                job,
                args.workers,
                rows,
                [],
                operator="document_minhash_deduplicator_with_uid",
                trace_num=args.trace_num,
                measure_trace_rss=True,
                cache_directory=args.reader_cache,
            )
            log = (job / "cli.log").read_text(encoding="utf-8", errors="replace")
            match = re.search(r"There are (\d+) clusters that includes multiple near-duplicate", log)
            clusters = int(match.group(1))
            scanned = "arrow" if "Checking MinHash bands" in log else "row"
            start = next(line[:23] for line in log.splitlines() if "Start clustering for " in line)
            finish = next(line[:23] for line in log.splitlines() if "clusters that includes multiple" in line)
            result["collision_scan_seconds"] = (
                datetime.fromisoformat(finish) - datetime.fromisoformat(start)
            ).total_seconds()
            result["collision_groups"] = clusters
            result["scan"] = scanned
            result["windowed_band_encoding"] = "Checking MinHash bands in windows" in log
            if scanned != ("row" if arm == "row_scan" else "arrow"):
                raise ValueError(f"Unexpected scan for {job.name}: {scanned}")
            fingerprint = result["retained"], result["trace"], clusters
            if expected is None:
                expected = fingerprint
            if fingerprint != expected:
                raise ValueError(f"Retained records, traces or cluster counts differ for {job.name}.")
            if cache != cached_arrow_files(args.reader_cache):
                raise ValueError(f"The Parquet reader cache changed for {job.name}.")
            report["runs"][arm].append(result)
            (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                pair,
                arm,
                result["seconds"],
                result["collision_scan_seconds"],
                result["peak_collision_scan_rss_mib"],
                result["peak_process_tree_rss_mib"],
                flush=True,
            )
    keys = (
        "seconds",
        "rows_per_second",
        "collision_scan_seconds",
        "peak_collision_scan_rss_mib",
        "peak_process_tree_rss_mib",
    )
    report["medians"] = {
        arm: {key: median(item[key] for item in runs) for key in keys} for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("before", "after", "row-scan", "input", "reader-cache", "output"):
        parser.add_argument(f"--{flag}", type=lambda value: Path(value).resolve(), required=flag != "row-scan")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--trace-num", type=int, default=319)
    args = parser.parse_args()
    if min(args.pairs, args.workers, args.trace_num) < 1:
        parser.error("Pair, worker, and trace counts must be positive.")
    benchmark(args)
