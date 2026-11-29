"""Compare a bounded review queue with a full-row sort after independent scoring jobs."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from benchmark_audit_cli import reference_paths
from benchmark_ngram_cli import OP, THRESHOLD, cli_dependencies, measure_cli, read_jsonl, run, sha256

FULL_SORT = """
import math
import sys
import pyarrow as pa
import pyarrow.parquet as pq
from data_juicer.utils.constant import Fields, StatsKeys

output, budget, threshold, *shards = sys.argv[1:]
table = pa.concat_tables([pq.read_table(path) for path in shards])
rows = table.to_pylist()
def priority(index):
    stats = rows[index][Fields.stats]
    ratio = stats[StatsKeys.contamination_ratio]
    return (-math.inf if math.isnan(ratio) else ratio, stats[StatsKeys.contamination_ngram_count] or 0, -index)
rejected = [index for index, row in enumerate(rows) if not row[Fields.stats][StatsKeys.contamination_ratio] <= float(threshold)]
chosen = sorted(rejected, key=priority, reverse=True)[:int(budget)]
pq.write_table(table.take(pa.array(chosen, type=pa.int64())), output)
"""


def score_shards(args, output, overlay, expected_ids):
    _, reference, cache = reference_paths(args.index_run.resolve())
    report = json.loads((args.ranked_run / "ranked-trace-results.json").read_text(encoding="utf-8"))
    (index,) = cache.glob("*.bin")
    assert sha256(index) == report["index_sha256"]
    original_mtime = index.stat().st_mtime_ns
    shards = sorted(args.ranked_run.resolve().glob("part-*.parquet"))
    scored = []
    all_kept = []
    for i, (shard, expected) in enumerate(zip(shards, report["shards"], strict=True)):
        assert sha256(shard) == expected["sha256"]
        tag = f"score-{i:02}"
        metrics, kept = run(
            args.scorer.resolve(), output, tag, shard, reference, cache, overlay, 2, scored_parquet=True
        )
        assert metrics["scored_rows"] == expected["rows"]
        assert index.stat().st_mtime_ns == original_mtime
        scored.append((output / tag / "scored.parquet", metrics))
        all_kept.extend(kept)
    assert all_kept == expected_ids
    assert sha256(index) == report["index_sha256"]
    return scored, report


def benchmark(args):
    root = args.output.resolve()
    root.mkdir(parents=True)
    overlay = [path.resolve() for path in args.pythonpath]
    ranked_job = args.ranked_run / "highest_overlap-0"
    expected_kept = [row["id"] for row in read_jsonl(ranked_job / "retained.jsonl")]
    expected_queue = read_jsonl(ranked_job / "trace" / f"sample_trace-{OP}.jsonl")
    scored, metadata = score_shards(args, root, overlay, expected_kept)
    inputs = [str(path) for path, _ in scored]
    assert len(expected_queue) == metadata["trace_budget"]
    checkout = args.review.resolve()
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(item) for item in [*overlay, checkout])}
    sessions = {"full_sort": [], "projected_selection": []}
    for repeat in range(args.repeats):
        for name in tuple(sessions) if repeat % 2 == 0 else tuple(reversed(sessions)):
            job = root / f"{name}-{repeat}"
            job.mkdir()
            destination = str(job / "review.parquet")
            budget = str(metadata["trace_budget"])
            threshold = str(THRESHOLD)
            if name == "full_sort":
                command = [sys.executable, "-c", FULL_SORT, destination, budget, threshold, *inputs]
            else:
                command = [
                    sys.executable,
                    "tools/postprocess/contamination_review.py",
                    "--output",
                    destination,
                    "--budget",
                    budget,
                    "--threshold",
                    threshold,
                    "--shards",
                    *inputs,
                ]
            metrics = measure_cli(command, checkout, environment, job / "cli.log")
            actual = pq.read_table(destination)
            assert actual["id"].to_pylist() == [row["id"] for row in expected_queue]
            if name == "full_sort" and repeat == 0:
                expected = actual
            assert actual.equals(expected), job.name
            metrics["rows_per_second"] = metadata["query_rows"] / metrics["seconds"]
            sessions[name].append(metrics)
            print(f"{job.name}: {metrics['seconds']:.3f}s, {metrics['peak_process_tree_rss_mib']:.1f} MiB", flush=True)

    scoring_seconds = sum(item["seconds"] for _, item in scored)
    summary = {}
    for name, trials in sessions.items():
        median_seconds = median(trial["seconds"] for trial in trials)
        summary[name] = {
            "merge_median_seconds": median_seconds,
            "merge_rows_per_second": metadata["query_rows"] / median_seconds,
            "merge_peak_rss_mib": max(trial["peak_process_tree_rss_mib"] for trial in trials),
            "serial_scoring_and_merge_seconds": scoring_seconds + median_seconds,
        }
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "query_rows": metadata["query_rows"],
        "reference_rows": metadata["reference_rows"],
        "scored_shards": [metrics for _, metrics in scored],
        "reference_index_sha256": metadata["index_sha256"],
        "matched_ranked_rows": len(expected_queue),
        "matched_retained_rows": len(expected_kept),
        "scoring_workers_per_job": 2,
        "serial_scoring_seconds": scoring_seconds,
        "merge_sessions": sessions,
        "summary": summary,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for arm, path in {"scorer": args.scorer, "review": checkout}.items()
        },
        "dependencies": cli_dependencies(checkout, overlay),
    }
    (root / "review-queue-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("scorer", "review", "ranked-run", "index-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=5)
    benchmark(parser.parse_args())
