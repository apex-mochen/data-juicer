"""Replay single-reference scoring and signed review with the same reference cache."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs
from benchmark_ngram_cli import cli_dependencies, run, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_suite_reservations import review


def replay(checkout, directory, inputs, reference, cache, options):
    directory.mkdir()
    indexes = directory / "index-cache"
    shutil.copytree(cache, indexes, ignore=shutil.ignore_patterns("*.lock"))
    jobs = [(f"score-{index:02d}", path, reference) for index, path in enumerate(inputs)]
    scoring, peak, results = score_jobs(checkout, directory / "jobs", jobs, 2, indexes, options, hash_outputs=False)
    shards = [directory / "jobs" / tag / "scored.parquet" for tag, _, _ in jobs]
    retained = [ids for _, ids in results]
    metrics, queue = review(
        checkout,
        directory,
        "review",
        shards,
        BUDGET,
        {},
        unique_id_key="id",
        payload_columns=PAYLOAD_COLUMNS,
    )
    scores = [pq.read_table(path) for path in shards]
    return {
        "score_and_export_seconds": scoring,
        "review_seconds": metrics["seconds"],
        "pipeline_seconds": scoring + metrics["seconds"],
        "peak_scoring_process_tree_rss_mib": peak,
        "retained_parquet_sha256": [sha256(path.with_name("retained.parquet")) for path in shards],
        "ordered_review_sha256": sha256(directory / "review.parquet"),
    }, (scores, retained, queue)


def benchmark(args):
    args.output.mkdir(parents=True)
    query = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(query) != 4:
        raise ValueError("expected four prepared inputs")
    inputs = query if args.jobs == 4 else [query]
    options = {"record_score_provenance": True, "stats_export_columns": list(PAYLOAD_COLUMNS)}
    primer = args.output / "first-rows.parquet"
    pq.write_table(pq.read_table(query[0]).slice(0, 16), primer)
    cache = args.output / "reference-cache"
    run(
        args.before,
        args.output,
        "prime",
        primer,
        args.reference,
        cache,
        [],
        1,
        scored_parquet=True,
        scoring_options=options,
        hash_outputs=False,
    )
    checkouts = {"baseline": args.before, "batched": args.after}
    trials = {name: [] for name in checkouts}
    expected = None
    for repeat in range(args.repeats):
        order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
        for mode in order:
            metrics, result = replay(
                checkouts[mode], args.output / f"pair-{repeat}-{mode}", inputs, args.reference, cache, options
            )
            if expected is None:
                expected = result
            assert all(left.equals(right) for left, right in zip(result[0], expected[0], strict=True))
            assert result[1] == expected[1] and result[2].equals(expected[2])
            trials[mode].append(metrics)
            print(f"Pair {repeat + 1} {mode}: {metrics['pipeline_seconds']:.3f}s", flush=True)
    rows = sum(map(len, expected[0]))
    retained = sum(map(len, expected[1]))
    assert (rows, retained, len(expected[2])) == (35189, 8396, BUDGET)
    summary = {}
    for name, values in trials.items():
        medians = {
            key: median(item[key] for item in values)
            for key in ("score_and_export_seconds", "review_seconds", "pipeline_seconds")
        }
        summary[name] = {**medians, "rows_per_second": rows / medians["pipeline_seconds"]}
    summary["identical_retained_parquet_bytes"] = (
        len({tuple(result["retained_parquet_sha256"]) for values in trials.values() for result in values}) == 1
    )
    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in checkouts.items()
        },
        "dependencies": cli_dependencies(args.after, []),
        "query_shard_sha256": [sha256(path) for path in query],
        "reference_sha256": sha256(args.reference),
        "scoring_jobs": args.jobs,
        "workers_per_job": 2,
        "scored_rows": rows,
        "retained_rows": retained,
        "review_rows": BUDGET,
        "identical_ordered_all_scores_retained_ids_and_review": True,
        "summary": summary,
        "trials": trials,
    }
    (args.output / "single-reference-batches-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "reference", "output"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--jobs", choices=(1, 4), type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use a positive repeat count")
    benchmark(args)
