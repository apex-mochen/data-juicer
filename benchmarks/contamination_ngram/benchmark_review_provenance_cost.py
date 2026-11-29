"""Measure strict provenance overhead from score jobs through review queue export."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_ngram_cli import (
    THRESHOLD,
    cli_dependencies,
    measure_cli,
    prepare,
    run,
    sha256,
)
from benchmark_review_queue_provenance import PROVENANCE, STATS, scores


def split_input(query, root, shard_count):
    table = pq.read_table(query)
    if not 1 <= shard_count <= table.num_rows:
        raise ValueError("shard count must be between one and the query row count")
    paths = []
    for index in range(shard_count):
        first = index * table.num_rows // shard_count
        end = (index + 1) * table.num_rows // shard_count
        path = root / f"input-{index:02}.parquet"
        pq.write_table(table.slice(first, end - first), path)
        paths.append(path)
    return table.num_rows, paths


def merge_review(checkout, session, inputs, overlay, budget, *, signed):
    destination = session / "review.parquet"
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(item) for item in [*overlay, checkout])}
    command = [
        sys.executable,
        "tools/postprocess/contamination_review.py",
        "--budget",
        str(budget),
        "--threshold",
        str(THRESHOLD),
        "--output",
        str(destination),
        *(["--require-score-provenance"] if signed else []),
        "--shards",
        *map(str, inputs),
    ]
    merge = measure_cli(command, checkout, environment, session / "merge.log")
    return merge, destination


def execute(checkout, root, tag, signed, shards, reference, overlay, workers, budget, *, cache=None):
    session = root / tag
    session.mkdir()
    scoring = []
    retained = []
    inputs = []
    for index, shard in enumerate(shards):
        job = f"score-{index:02}"
        metrics, kept = run(
            checkout,
            session,
            job,
            shard,
            reference,
            cache,
            overlay,
            workers,
            scored_parquet=True,
            scoring_options={"record_score_provenance": signed},
        )
        retained.extend(kept)
        scoring.append(metrics)
        inputs.append(session / job / "scored.parquet")

    merge, destination = merge_review(checkout, session, inputs, overlay, budget, signed=signed)
    score_seconds = sum(metrics["seconds"] for metrics in scoring)
    elapsed = score_seconds + merge["seconds"]
    measured = {
        "tag": tag,
        "scoring": scoring,
        "merge": merge,
        "serial_scoring_seconds": score_seconds,
        "seconds": elapsed,
        "peak_process_tree_rss_mib": max(stage["peak_process_tree_rss_mib"] for stage in [*scoring, merge]),
        "scored_bytes": sum(path.stat().st_size for path in inputs),
    }
    print(f"{tag}: {elapsed:.3f}s including {merge['seconds']:.3f}s for review export", flush=True)
    return measured, inputs, retained, destination


def benchmark(args):
    checkout, root = args.checkout.resolve(), args.output.resolve()
    root.mkdir(parents=True)
    overlay = [path.resolve() for path in args.pythonpath]
    if args.corpus:
        query, reference, _, _ = prepare(args.corpus.resolve(), root, args.query_rows, args.budget)
    else:
        query, reference = args.query.resolve(), args.reference.resolve()
    query_rows, shards = split_input(query, root, args.shards)
    with reference.open("rb") as stream:
        reference_rows = sum(1 for _ in stream)

    trials = {"unsigned": [], "strict": []}
    retained_oracle = queue_oracle = None
    for repeat in range(args.repeats):
        pair = {}
        for name in tuple(trials) if repeat % 2 == 0 else tuple(reversed(trials)):
            tag = f"{repeat}-{name}"
            signed = name == "strict"
            metrics, scored, retained, destination = execute(
                checkout, root, tag, signed, shards, reference, overlay, args.workers, args.budget
            )
            assert sum(stage["scored_rows"] for stage in metrics["scoring"]) == query_rows, tag
            ordered_queue = pq.read_table(destination).to_pylist()
            assert len(ordered_queue) == args.budget, tag
            if signed:
                for row in ordered_queue:
                    assert len(row[STATS].pop(PROVENANCE)) == 64, tag
            if retained_oracle is None:
                retained_oracle, queue_oracle = retained, ordered_queue
            assert retained == retained_oracle and ordered_queue == queue_oracle, tag
            pair[name] = scored
            metrics["rows_per_second"] = query_rows / metrics["seconds"]
            trials[name].append(metrics)
        for unsigned, strict in zip(pair["unsigned"], pair["strict"], strict=True):
            assert all(old.equals(new) for old, new in zip(scores(unsigned), scores(strict), strict=True))

    summary = {}
    for name, sessions in trials.items():
        seconds = median(trial["seconds"] for trial in sessions)
        summary[name] = {
            "median_seconds": seconds,
            "rows_per_second": query_rows / seconds,
            "median_scoring_seconds": median(trial["serial_scoring_seconds"] for trial in sessions),
            "median_merge_seconds": median(trial["merge"]["seconds"] for trial in sessions),
            "max_sampled_rss_mib": max(trial["peak_process_tree_rss_mib"] for trial in sessions),
            "scored_bytes": sessions[0]["scored_bytes"],
        }
    results = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": cli_dependencies(checkout, overlay),
        "query_rows": query_rows,
        "query_sha256": sha256(query),
        "reference_rows": reference_rows,
        "reference_sha256": sha256(reference),
        "input_shard_sha256": [sha256(path) for path in shards],
        "workers_per_job": args.workers,
        "ordered_retained_rows_matched": len(retained_oracle),
        "ordered_review_records_matched_excluding_provenance": len(queue_oracle),
        "all_overlap_scores_and_counts_matched_in_each_pair": True,
        "trials": trials,
        "summary": summary,
    }
    (root / "review-provenance-cost-results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--corpus", type=Path, help="Combined public corpus used to prepare queries and reference")
    sources.add_argument("--query", type=Path, help="Previously prepared query Parquet in replay order")
    parser.add_argument("--reference", type=Path, help="Reference JSONL used with --query")
    parser.add_argument("--query-rows", type=int, default=35189)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=319)
    args = parser.parse_args()
    if (args.query is None) != (args.reference is None):
        parser.error("--query and --reference must be supplied together")
    if min(args.repeats, args.workers, args.budget) < 1:
        parser.error("--repeats, --workers, and --budget must be positive")
    benchmark(args)
