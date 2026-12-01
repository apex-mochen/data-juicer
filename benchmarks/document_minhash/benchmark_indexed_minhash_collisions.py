"""Compare collision scanning after exact deduplication with warm hash caches."""

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

import datasets
import pyarrow as pa
from benchmark_exact_document import cache_manifest
from benchmark_indexed_minhash_workflow import EXACT, MINHASH, PIPELINE, matching_outputs, minhash_files, read_times
from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark


REORDERED_DATASET_PIPELINE = """\
from data_juicer.config import init_configs
from data_juicer.core import DefaultExecutor

if __name__ == "__main__":
    executor = DefaultExecutor(init_configs())
    dataset = executor.dataset_builder.load_dataset()
    dataset = dataset.with_format(None, columns=list(reversed(dataset.column_names)))
    executor.run(dataset=dataset)
"""


def read_collision_times(log):
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    markers = ("Start clustering for ", "clusters that includes multiple near-duplicate samples")
    start, end = (datetime.fromisoformat(next(line[:23] for line in lines if marker in line)) for marker in markers)
    return {
        **read_times(log),
        "collision_seconds": (end - start).total_seconds(),
        "arrow_scan": any("Checking MinHash bands" in line for line in lines),
    }


def compare(args, report, checkouts, documents):
    output = args.output / str(documents)
    output.mkdir()
    source = output / "input.parquet"
    input_rows = input_for_benchmark(args.source, source, documents, 2, False, args.payload_bytes, "adjacent")
    cache = output / "reader-cache"

    def measure(arm, name):
        result = run(
            checkouts[arm],
            source,
            output / name,
            args.workers,
            input_rows,
            [],
            use_cache=True,
            trace_num=319,
            cache_directory=cache,
            read_stage_times=read_collision_times,
            pipeline=PIPELINE,
            entry_args=args.entry_args,
        )
        if result[f"{EXACT}_retained"] != documents or result["arrow_scan"] != (arm == "after"):
            raise ValueError(f"Unexpected exact retention or collision path in {name}")
        (output / name / "retained.jsonl").unlink()
        print(documents, name, result["seconds"], result["collision_seconds"], flush=True)
        return result

    warmup = measure("before", "warmup")
    manifest = cache_manifest(cache)
    signatures = minhash_files(cache, manifest)
    if len(signatures) != args.workers or any(row["columns"] != ["__dj__minhash"] for row in signatures.values()):
        raise ValueError("The combined checkout did not write the projected MinHash cache")
    runs = {name: [] for name in checkouts}
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            result = measure(arm, f"pair-{pair}-{arm}")
            if matching_outputs(result) != matching_outputs(warmup) or cache_manifest(cache) != manifest:
                raise ValueError(f"Output or hash-cache manifest changed in {arm}, pair {pair}")
            runs[arm].append(result)
    keys = ("seconds", "rows_per_second", "peak_process_tree_rss_mib", "collision_seconds", f"{MINHASH}_seconds")
    report["workloads"][str(documents)] = {
        "input_rows": input_rows,
        "input": digest(source),
        "exact_retained": documents,
        "cache": manifest,
        "warmup": warmup,
        "runs": runs,
        "median": {arm: {key: median(row[key] for row in values) for key in keys} for arm, values in runs.items()},
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    checkouts = {"before": args.before, "after": args.after}
    if args.reorder_format:
        args.entry_args = ("-c", REORDERED_DATASET_PIPELINE)
    else:
        args.entry_args = ("tools/process_data.py",)
    report = {
        "source": digest(args.source),
        "payload_bytes": args.payload_bytes,
        "workers": args.workers,
        "reordered_format": args.reorder_format,
        "trace_budget_per_operator": 319,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
        },
        "revisions": {
            arm: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for arm, path in checkouts.items()
        },
        "workloads": {},
    }
    for documents in args.documents:
        compare(args, report, checkouts, documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "source", "output"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--documents", nargs="+", type=int, default=(16384, 65536))
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--reorder-format", action="store_true")
    args = parser.parse_args()
    if min(args.documents) < 10000 or min(args.workers, args.payload_bytes, args.pairs) < 1:
        parser.error("Use at least 10,000 documents and positive payload size, workers and pairs")
    main(args)
