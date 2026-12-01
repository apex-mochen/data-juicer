"""Compare streaming trace reduction in a warm, indexed deduplication pipeline."""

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
import pyarrow.parquet as pq
from benchmark_exact_document import cache_manifest
from benchmark_indexed_minhash_collisions import REORDERED_DATASET_PIPELINE, read_collision_times
from benchmark_indexed_minhash_workflow import EXACT, MINHASH, PIPELINE, matching_outputs
from benchmark_multilingual import digest, run


def read_trace_times(path):
    result = read_collision_times(path)
    log = path.read_text(encoding="utf-8", errors="replace").splitlines()
    markers = ("clusters that includes multiple near-duplicate samples", f"OP [{MINHASH}] Done in")
    clustered, finished = (datetime.fromisoformat(next(line[:23] for line in log if word in line)) for word in markers)
    return {**result, "post_cluster_seconds": (finished - clustered).total_seconds()}


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    row_count = pq.ParquetFile(args.source).metadata.num_rows
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "source": digest(args.source),
        "input_rows": row_count,
        "workers": args.workers,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
        },
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "budgets": {},
    }

    def measure(arm, label, budget):
        job = args.output / label
        result = run(
            checkouts[arm],
            args.source,
            job,
            args.workers,
            row_count,
            [],
            use_cache=True,
            trace_num=budget,
            trace_operators=(EXACT, MINHASH),
            cache_directory=args.cache,
            read_stage_times=read_trace_times,
            pipeline=PIPELINE,
            entry_args=("-c", REORDERED_DATASET_PIPELINE),
        )
        assert result["arrow_scan"], f"Arrow scan did not run in {label}"
        assert 0 < result["trace"][MINHASH]["lines"] <= budget
        assert result["trace"][EXACT]["lines"] == budget
        (job / "retained.jsonl").unlink()
        print(label, round(result["seconds"], 3), round(result["post_cluster_seconds"], 3), flush=True)
        return result

    report["warmup"] = measure("before", "warmup", args.budgets[0])
    signature_shards = cache_manifest(args.cache)
    assert signature_shards, "The warmup did not populate the operator cache"
    report["cache"] = signature_shards
    for budget in args.budgets:
        runs = {arm: [] for arm in checkouts}
        expected = None
        for pair in range(args.pairs):
            for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
                result = measure(arm, f"{budget}-{pair}-{arm}", budget)
                if expected is None:
                    expected = matching_outputs(result)
                assert matching_outputs(result) == expected
                assert result["retained"] == report["warmup"]["retained"]
                assert cache_manifest(args.cache) == signature_shards
                runs[arm].append(result)
        keys = ("seconds", "rows_per_second", "post_cluster_seconds", "collision_seconds", "peak_process_tree_rss_mib")
        report["budgets"][str(budget)] = {
            "runs": runs,
            "medians": {arm: {key: median(run[key] for run in data) for key in keys} for arm, data in runs.items()},
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "cache", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--budgets", type=int, nargs="+", default=(319, 4096))
    main(parser.parse_args())
