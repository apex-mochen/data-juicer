"""Compare budgeted exact-dedup trace selection through the standalone CLI."""

import argparse
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from statistics import median

import datasets
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from benchmark_exact_document import cache_manifest, stage_times
from benchmark_multilingual import digest, run


def processing_times(log_path):
    log = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"OP \[document_deduplicator\] Done in ([\d.]+)s\. Left (\d+) samples", log)
    if not match:
        raise ValueError(f"Missing exact deduplication timing in {log_path}")
    return {**stage_times(log_path), "operator_seconds": float(match[1]), "retained_rows": int(match[2])}


def compare(args, source, case):
    output = args.output / case
    output.mkdir()
    row_count = pq.ParquetFile(source).metadata.num_rows
    cache = output / "reader-cache"
    checkouts = {"before": args.before, "after": args.after}

    def measure(arm, name):
        return run(
            checkouts[arm],
            source,
            output / name,
            args.workers,
            row_count,
            [],
            use_cache=True,
            operator="document_deduplicator",
            operator_args={},
            trace_num=args.trace_budget,
            cache_directory=cache,
            read_stage_times=processing_times,
        )

    def exports(result):
        return {key: result[key] for key in ("retained_rows", "retained", "trace")}

    initial = measure("before", "warmup")
    shards = cache_manifest(cache)
    if not shards:
        raise ValueError("The warmup did not write an Arrow hash cache")
    runs = {arm: [] for arm in checkouts}
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            result = measure(arm, f"pair-{pair}-{arm}")
            if exports(result) != exports(initial) or cache_manifest(cache) != shards:
                raise ValueError(f"Export or cache changed in {case}, pair {pair}, {arm}")
            runs[arm].append(result)
            print(
                case,
                pair,
                arm,
                result["seconds"],
                result["operator_seconds"],
                result["peak_process_tree_rss_mib"],
                flush=True,
            )
    metrics = ("seconds", "rows_per_second", "operator_seconds", "peak_process_tree_rss_mib")
    return {
        "input_rows": row_count,
        "input_file": digest(source),
        "same_exports_and_hash_cache": True,
        "warmup": initial,
        "runs": runs,
        "median": {arm: {key: median(row[key] for row in values) for key in metrics} for arm, values in runs.items()},
    }


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    original = pq.read_table(args.source)
    expanded = args.output / "expanded.parquet"
    with pq.ParquetWriter(expanded, original.schema) as writer:
        writer.write_table(original, row_group_size=4096)
        for copy_id in range(1, args.copies):
            text = pc.binary_join_element_wise(original["text"], "", f"\n[Benchmark copy {copy_id}]")
            copy = original.set_column(original.schema.get_field_index("text"), "text", text)
            writer.write_table(copy, row_group_size=4096)
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "pyarrow": pa.__version__,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for arm, path in (("before", args.before), ("after", args.after))
        },
        "copies": args.copies,
        "trace_budget": args.trace_budget,
        "workers": args.workers,
        "hash_seed": 0,
        "results": {},
    }
    for case, source in (("source", args.source), ("expanded", expanded)):
        report["results"][case] = compare(args, source, case)
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--copies", default=4, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--pairs", default=3, type=int)
    parser.add_argument("--trace-budget", default=319, type=int)
    args = parser.parse_args()
    if args.copies < 2 or min(args.workers, args.pairs, args.trace_budget) < 1:
        parser.error("Use at least two corpus copies and positive workers, pairs, and trace budget")
    main(args)
