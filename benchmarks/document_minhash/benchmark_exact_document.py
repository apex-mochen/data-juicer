"""Compare exact-document deduplication from Parquet through retained and trace JSONL."""

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark


def stage_times(log_path):
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    markers = ("Processing data with DAG monitoring", "Exporting dataset to disk...", "EVENT[job_complete]")
    start, export, completed = (
        datetime.fromisoformat(next(line[:23] for line in lines if marker in line)) for marker in markers
    )
    return {
        "processing_and_trace_seconds": (export - start).total_seconds(),
        "dataset_export_seconds": (completed - export).total_seconds(),
    }


def cache_manifest(directory):
    return {
        path.relative_to(directory).as_posix(): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(directory.rglob("cache-*.arrow"))
    }


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    rows = input_for_benchmark(args.source, source, args.documents, args.copies, False, args.payload_bytes, args.order)
    os.environ["PYTHONHASHSEED"] = "0"
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "input_rows": rows,
        "source_sha256": digest(args.source)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "documents": args.documents,
        "copies": args.copies,
        "order": args.order,
        "payload_bytes": args.payload_bytes,
        "workers": args.workers,
        "trace_budget": 319,
        "hash_seed": 0,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {"before": [], "after": []},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            cache = args.output / f"pair-{pair}-{arm}-cache"
            phases = ("cold", "warm") if args.warm else ("cold",)
            sessions = {}
            for phase in phases:
                result = run(
                    checkouts[arm],
                    source,
                    args.output / f"pair-{pair}-{arm}-{phase}",
                    args.workers,
                    rows,
                    [],
                    use_cache=args.warm,
                    operator="document_deduplicator",
                    operator_args={},
                    trace_num=319,
                    cache_directory=cache,
                    read_stage_times=stage_times,
                )
                fingerprints = result["retained"], result["trace"]
                if expected is None:
                    expected = fingerprints
                if fingerprints != expected:
                    raise ValueError(f"Export differed in pair {pair}, {arm} {phase}")
                if args.warm:
                    result["cache"] = cache_manifest(cache)
                sessions[phase] = result
                print(pair, arm, phase, json.dumps(result), flush=True)
            if args.warm:
                initial_cache = sessions["cold"]["cache"]
                sessions["warm"]["reused_hash_cache"] = (
                    bool(initial_cache) and initial_cache == sessions["warm"]["cache"]
                )
            report["runs"][arm].append(sessions)
            (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    keys = ("seconds", "processing_and_trace_seconds", "rows_per_second", "peak_process_tree_rss_mib")
    report["medians"] = {
        arm: {phase: {key: median(row[phase][key] for row in runs) for key in keys} for phase in phases}
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--payload-bytes", type=int, default=0)
    parser.add_argument("--order", choices=("source", "adjacent", "separated"), default="source")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--warm", action="store_true")
    options = parser.parse_args()
    if (
        min(options.documents, options.copies, options.pairs, options.workers) < 1
        or options.payload_bytes < 0
        or (options.order == "source" and options.copies != 1)
    ):
        parser.error("Use positive sizes and worker counts, nonnegative payload bytes, and one copy in source order")
    main(options)
