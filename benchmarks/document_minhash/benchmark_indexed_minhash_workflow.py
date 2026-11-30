"""Compare indexed standalone MinHash with exact deduplication upstream."""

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
from benchmark_exact_document import cache_manifest, stage_times
from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark

EXACT = "document_deduplicator"
MINHASH = "document_minhash_deduplicator"
PIPELINE = [
    {EXACT: {}},
    {MINHASH: {"tokenization": "character", "window_size": 10, "num_permutations": 128, "jaccard_threshold": 0.7}},
]


def read_times(log_path):
    log = log_path.read_text(encoding="utf-8", errors="replace")
    result = stage_times(log_path)
    for name in (EXACT, MINHASH):
        match = re.search(rf"OP \[{name}\] Done in ([\d.]+)s\. Left (\d+) samples", log)
        if not match:
            raise ValueError(f"Missing {name} timing in {log_path}")
        result[f"{name}_seconds"] = float(match[1])
        result[f"{name}_retained"] = int(match[2])
    return result


def matching_outputs(result):
    return {key: result[key] for key in ("retained", "trace", f"{EXACT}_retained", f"{MINHASH}_retained")}


def minhash_files(directory, manifest):
    files = {}
    for name, stat in manifest.items():
        with pa.memory_map(str(directory / name), "r") as handle:
            columns = pa.ipc.open_stream(handle).schema.names
            if "__dj__minhash" in columns:
                files[name] = {**stat, "columns": columns}
    return files


def compare_projected_cache(args, report, measure):
    cache = args.output / "shared-cache"

    def shards(arm):
        files = minhash_files(cache, cache_manifest(cache))
        if len(files) != args.workers:
            raise ValueError(f"Expected {args.workers} MinHash shards from {arm}, got {list(files)}")
        if any((item["columns"] == ["__dj__minhash"]) != (arm == "after") for item in files.values()):
            raise ValueError(f"Unexpected MinHash cache schema for {arm}")
        return files

    def evict(files):
        for name in files:
            (cache / name).unlink()

    report["reader_warmup"] = measure("before", "warmup-reader", cache, True)
    evict(shards("before"))
    unchanged = cache_manifest(cache)
    if not unchanged:
        raise ValueError("The warmup did not leave an exact-hash cache")
    for pair in range(args.pairs):
        for arm in ("before", "after") if pair % 2 == 0 else ("after", "before"):
            result = measure(arm, f"pair-{pair}-{arm}", cache, True)
            files = shards(arm)
            result["minhash_shards"] = files
            result["minhash_cache_bytes"] = sum(item["bytes"] for item in files.values())
            report["runs"][arm].append(result)
            if pair == 0:
                replay = measure(arm, f"replay-{arm}", cache, True)
                if shards(arm) != files:
                    raise ValueError(f"{arm} replay changed its MinHash cache")
                report["cache_round_trips"].append({"arm": arm, "replayed": replay})
            evict(files)
            if cache_manifest(cache) != unchanged:
                raise ValueError(f"{arm} changed the shared exact-hash cache")


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    source = args.output / "input.parquet"
    rows = input_for_benchmark(args.source, source, args.documents, 2, False, args.payload_bytes, args.order)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "revisions": {
            arm: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for arm, path in checkouts.items()
        },
        "input": digest(source),
        "source": digest(args.source),
        "input_rows": rows,
        "workers": args.workers,
        "payload_bytes": args.payload_bytes,
        "duplicate_order": args.order,
        "mode": "projected-cache" if args.projection else "arrow-batch",
        "trace_budget_per_operator": 319,
        "hash_seed": 0,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "pyarrow": pa.__version__,
        "runs": {"before": [], "after": []},
        "cache_round_trips": [],
    }
    expected = None

    def measure(arm, label, directory, use_cache):
        nonlocal expected
        result = run(
            checkouts[arm],
            source,
            args.output / label,
            args.workers,
            rows,
            [],
            use_cache=use_cache,
            trace_num=319,
            cache_directory=directory,
            read_stage_times=read_times,
            pipeline=PIPELINE,
        )
        if expected is None:
            expected = matching_outputs(result)
        if result[f"{EXACT}_retained"] != args.documents:
            raise ValueError(f"Exact deduplication retained an unexpected number of rows in {label}")
        if matching_outputs(result) != expected:
            raise ValueError(f"Export changed in {label}")
        if args.projection:
            # Keep the checksums, timings, and trace files from each CLI session.
            (args.output / label / "retained.jsonl").unlink()
        print(label, result["seconds"], result[f"{MINHASH}_seconds"], result["peak_process_tree_rss_mib"], flush=True)
        return result

    if args.projection:
        compare_projected_cache(args, report, measure)
    else:
        compare_arrow_batches(args, report, measure, checkouts)
    keys = ("seconds", "rows_per_second", f"{EXACT}_seconds", f"{MINHASH}_seconds", "peak_process_tree_rss_mib")
    if args.projection:
        keys += ("minhash_cache_bytes",)
    report["median"] = {
        arm: {key: median(item[key] for item in runs) for key in keys} for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_arrow_batches(args, report, measure, checkouts):
    reader = args.output / "reader"
    report["reader_warmup"] = measure("before", "warmup-reader", reader, False)
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            report["runs"][arm].append(measure(arm, f"pair-{pair}-{arm}", reader, False))
    for writer, reader in (("before", "after"), ("after", "before")):
        cache = args.output / f"cache-{writer}"
        written = measure(writer, f"write-cache-{writer}", cache, True)
        manifest = cache_manifest(cache)
        signature_shards = minhash_files(cache, manifest)
        if len(signature_shards) != args.workers:
            raise ValueError(f"Expected {args.workers} MinHash shards from {writer}, got {signature_shards}")
        replayed = measure(reader, f"read-cache-{writer}-with-{reader}", cache, True)
        if cache_manifest(cache) != manifest:
            raise ValueError(f"Cache changed after switching from {writer} to {reader}")
        report["cache_round_trips"].append(
            {
                "writer": writer,
                "reader": reader,
                "write": written,
                "replay": replayed,
                "cache": manifest,
                "minhash_shards": list(signature_shards),
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--documents", type=int, default=12288)
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--order", choices=("adjacent", "separated"), default="adjacent")
    parser.add_argument("--projection", action="store_true")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.documents, args.pairs, args.workers) < 1 or args.payload_bytes < 0:
        parser.error("Use positive documents, pairs, and workers and nonnegative payload bytes")
    main(args)
