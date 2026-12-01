"""Compare projected hashes after a field filter in the standalone CLI."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from statistics import median

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_exact_document import cache_manifest, stage_times
from benchmark_indexed_minhash_workflow import MINHASH, PIPELINE as MINHASH_PIPELINE
from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark

FILTER = "specified_field_filter"
EXACT = "document_deduplicator"
HASH = "__dj__hash"
PIPELINE = [{FILTER: {"field_key": "quality", "target_value": ["keep"]}}, {EXACT: {}}]


def read_times(log_path):
    log = log_path.read_text(encoding="utf-8", errors="replace")
    result = stage_times(log_path)
    for op in (FILTER, EXACT):
        match = re.search(rf"OP \[{op}\] Done in ([\d.]+)s\. Left (\d+) samples", log)
        if not match:
            raise ValueError(f"Missing {op} timing in {log_path}")
        result[f"{op}_seconds"] = float(match[1])
        result[f"{op}_retained"] = int(match[2])
    return result


def prepare(args, output, width):
    triplets = output / "triplets.parquet"
    count = input_for_benchmark(args.source, triplets, args.documents, 3, False, width, "adjacent")
    rows = pq.read_table(triplets)
    positions = range(count)
    quality = pa.array(["drop" if index % 3 == 1 else "keep" for index in positions])
    rows = rows.append_column("row_position", pa.array(positions)).append_column("quality", quality)
    source = output / "input.parquet"
    pq.write_table(rows, source, row_group_size=4096)
    triplets.unlink()
    first = {}
    for index, value in enumerate(rows["text"].to_pylist()):
        if index % 3 != 1:
            first.setdefault(hashlib.md5(value.strip().encode("utf-8")).hexdigest(), index)
    return source, count, list(first.values())


def hash_files(cache):
    selected = {}
    for name, entry in cache_manifest(cache).items():
        with pa.memory_map(str(cache / name), "r") as handle:
            columns = pa.ipc.open_stream(handle).schema.names
        if HASH in columns:
            selected[name] = {**entry, "columns": columns}
    return selected


def compare(args, width, checkouts):
    output = args.output / str(width)
    output.mkdir()
    source, rows, expected_positions = prepare(args, output, width)
    cache = output / "reader-cache"
    # The filter's internal Datasets map serializes the operator when building
    # its key. Hold that operator setting fixed across independent CLI jobs.
    op_work_dir = (output / "operator-work").as_posix()
    pipeline = [{op: {**options, "work_dir": op_work_dir}} for item in PIPELINE for op, options in item.items()]
    expected_outputs = None

    def measure(arm, name):
        nonlocal expected_outputs
        job = output / name
        result = run(
            checkouts[arm],
            source,
            job,
            args.workers,
            rows,
            [],
            use_cache=True,
            trace_num=319,
            cache_directory=cache,
            read_stage_times=read_times,
            pipeline=pipeline,
            trace_operators=(EXACT,),
        )
        with (job / "retained.jsonl").open(encoding="utf-8") as records:
            positions = [json.loads(line)["row_position"] for line in records]
        if positions != expected_positions or result[f"{FILTER}_retained"] != 2 * args.documents:
            raise ValueError(f"Unexpected filter or deduplication output in {name}")
        outputs = {
            "retained": result["retained"],
            "trace": result["trace"],
            "stats": digest(job / "retained_stats.jsonl"),
        }
        expected_outputs = outputs if expected_outputs is None else expected_outputs
        if outputs != expected_outputs:
            raise ValueError(f"Export changed in {name}")
        result["stats"] = outputs["stats"]
        for name_to_remove in ("retained.jsonl", "retained_stats.jsonl"):
            (job / name_to_remove).unlink()
        print(width, name, result["seconds"], result[f"{EXACT}_seconds"], flush=True)
        return result

    def shards(arm):
        files = hash_files(cache)
        if len(files) != args.workers:
            raise ValueError(f"Expected {args.workers} hash shards in {arm}, got {files}")
        if any((item["columns"] == [HASH]) != (arm == "after") for item in files.values()):
            raise ValueError(f"Unexpected hash cache schema in {arm}")
        return files

    def evict(files):
        for name in files:
            (cache / name).unlink()

    warmup = {}
    for arm in checkouts:
        warmup[arm] = measure(arm, f"warm-reader-and-filter-{arm}")
        evict(shards(arm))
    unchanged = cache_manifest(cache)
    if not unchanged:
        raise ValueError("Warmup did not populate filter caches")

    runs = {name: [] for name in checkouts}
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            cold = measure(arm, f"pair-{pair}-{arm}-cold")
            files = shards(arm)
            warm = measure(arm, f"pair-{pair}-{arm}-warm")
            if files != shards(arm):
                raise ValueError(f"{arm} did not reuse the exact hash cache")
            evict(files)
            current = cache_manifest(cache)
            if any(current.get(name) != stat for name, stat in unchanged.items()):
                raise ValueError(f"{arm} rewrote a populated non-hash cache")
            added = {name: stat for name, stat in current.items() if name not in unchanged}
            runs[arm].append({"cold": cold, "warm": warm, "exact_hash_shards": files, "non_hash_shards_added": added})
            unchanged = current
    metrics = ("seconds", "rows_per_second", f"{EXACT}_seconds", "peak_process_tree_rss_mib")
    return {
        "input": digest(source),
        "rows": rows,
        "filtered_rows": warmup["before"][f"{FILTER}_retained"],
        "retained_rows": len(expected_positions),
        "warmup": warmup,
        "runs": runs,
        "median": {
            arm: {
                phase: {key: median(row[phase][key] for row in values) for key in metrics} for phase in ("cold", "warm")
            }
            for arm, values in runs.items()
        },
    }


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "source": digest(args.source),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "pyarrow": pa.__version__,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for arm, path in checkouts.items()
        },
        "trace_budget": 319,
        "workers": args.workers,
        "cases": {},
    }
    if args.verify_minhash:
        report["integrated"] = verify_minhash(args, checkouts)
    else:
        for width in args.widths:
            report["cases"][width] = compare(args, width, checkouts)
            (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def verify_minhash(args, checkouts):
    source, rows, expected_exact = prepare(args, args.output, args.widths[0])
    results = {}
    expected_exports = None
    for arm, checkout in checkouts.items():
        job = args.output / arm
        result = run(
            checkout,
            source,
            job,
            args.workers,
            rows,
            [],
            use_cache=True,
            trace_num=319,
            cache_directory=args.output / f"{arm}-cache",
            read_stage_times=read_times,
            pipeline=PIPELINE + MINHASH_PIPELINE[-1:],
            trace_operators=(EXACT, MINHASH),
        )
        if result[f"{EXACT}_retained"] != len(expected_exact):
            raise ValueError(f"Unexpected exact retention in {arm}")
        exports = result["retained"], result["trace"], digest(job / "retained_stats.jsonl")
        expected_exports = exports if expected_exports is None else expected_exports
        if exports != expected_exports:
            raise ValueError(f"Filter, exact deduplication, and MinHash exports differ in {arm}")
        results[arm] = {**result, "stats": exports[-1]}
    return {"input": digest(source), "rows": rows, "payload_bytes": args.widths[0], "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--documents", type=int, default=12288)
    parser.add_argument("--widths", nargs="+", type=int, default=(256, 8192))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--verify-minhash", action="store_true")
    args = parser.parse_args()
    if min(args.documents, args.workers, args.pairs, *args.widths) < 1:
        parser.error("Use positive document counts, widths, workers and pairs")
    main(args)
