"""Replay contamination scoring changes through native exports and signed review."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs, suite_options
from benchmark_ngram_cli import cli_dependencies, sha256
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import (
    MERGE_LOG,
    RESERVATION,
    SUITES,
    load_output,
    run_arm,
)


def independent_jobs(checkout, session, shards, refs, expected, workers, concurrency, *, scoring_options=None):
    first_ref = next(iter(refs.values()))
    jobs = [(f"score-{i:02d}", path, first_ref) for i, path in enumerate(shards)]
    options = {**suite_options(refs), **(scoring_options or {})}
    seconds, rss, metrics = score_jobs(checkout, session, jobs, workers, None, options, concurrency=concurrency)
    paths, scores, retained = load_output(session)
    merge, queue = review(checkout, session, "reserved", paths, 319, RESERVATION)
    assert scores.equals(expected[0]) and retained == expected[1] and queue.equals(expected[2]), session
    logs = [(path.parent / "cli.log").read_text(encoding="utf-8", errors="replace") for path in paths]
    return {
        "scoring_seconds": seconds,
        "review_seconds": merge["seconds"],
        "pipeline_seconds": seconds + merge["seconds"],
        "peak_scoring_rss_mib": rss,
        "preparation_seconds_by_job": [job["operator_preparation_seconds"] for job, _ in metrics],
        "merged_block_builds_logged": sum(log.count(MERGE_LOG) for log in logs),
    }


def benchmark(args):
    dataset, output = args.prepared_run.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    refs = {name: dataset / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    query_paths = sorted(dataset.glob("input-*.parquet"))
    prior = dataset / "round-0"
    _, scores, retained = load_output(prior)
    queue = pq.read_table(prior / "reserved.parquet")
    expected = scores, retained, queue
    assert len(query_paths) == 4 and scores.num_rows == 35189 and queue.num_rows == 319
    shards = query_paths
    if args.scoring_jobs < len(query_paths):
        shards_per_job = len(query_paths) // args.scoring_jobs
        shards = [query_paths[i : i + shards_per_job] for i in range(0, len(query_paths), shards_per_job)]
    checkouts = {"baseline": args.before.resolve(), "candidate": args.after.resolve()}
    scoring_options = {"batch_mode": True, "skip_op_error": False} if args.strict_batch else {}
    trials = {}
    modes = (("independent", args.repeats), ("shared_cold", args.shared_repeats), ("shared_warm", args.warm_repeats))
    for mode, repeats in modes:
        trials[mode] = {name: [] for name in checkouts}
        for repeat in range(repeats):
            order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
            for name in order:
                session = output / f"{mode}-{repeat}-{name}"
                common = checkouts[name], session, shards, refs, expected, args.workers, args.concurrency
                if mode == "independent":
                    result = independent_jobs(*common, scoring_options=scoring_options)
                    assert result["merged_block_builds_logged"] == len(shards), session
                else:
                    warm = mode == "shared_warm"
                    prime = (args.warm_cache or output / "shared_cold-0-baseline" / "index-cache") if warm else None
                    result = run_arm(*common, prime=prime, scoring_options=scoring_options)
                    assert result["merged_block_builds_logged"] == (0 if warm else 1), session
                    assert result["reference_builds"] == (0 if warm else len(refs)), session
                trials[mode][name].append(result)
                print(
                    f"{session.name}: {result['pipeline_seconds']:.3f}s / {result['peak_scoring_rss_mib']:.0f} MiB",
                    flush=True,
                )
            if mode != "independent":
                assert (
                    trials[mode]["baseline"][-1]["merged_block_cache_sha256"]
                    == trials[mode]["candidate"][-1]["merged_block_cache_sha256"]
                )

    summary = {}
    for mode, arms in trials.items():
        if not arms["baseline"]:
            continue
        summary[mode] = {}
        for name, samples in arms.items():
            wall = median(sample["pipeline_seconds"] for sample in samples)
            summary[mode][name] = {
                "median_pipeline_seconds": wall,
                "rows_per_second": scores.num_rows / wall,
                "median_slowest_job_preparation_seconds": median(
                    max(sample["preparation_seconds_by_job"]) for sample in samples
                ),
                "peak_scoring_rss_mib": max(sample["peak_scoring_rss_mib"] for sample in samples),
            }
    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
            for name, tree in checkouts.items()
        },
        "dependencies": cli_dependencies(checkouts["candidate"], []),
        "query_rows": scores.num_rows,
        "retain_rows": len(retained),
        "review_rows": queue.num_rows,
        "suite_reservation": RESERVATION,
        "scoring_options": scoring_options,
        "scoring_jobs": len(shards),
        "concurrent_jobs": args.concurrency,
        "workers_per_job": args.workers,
        "query_shard_sha256": [sha256(path) for path in query_paths],
        "reference_sha256_by_suite": {name: sha256(path) for name, path in refs.items()},
        "scores_retentions_and_review_queue_identical": True,
        "summary": summary,
        "trials": trials,
    }
    (output / "suite-index-membership-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--shared-repeats", type=int, default=2)
    parser.add_argument("--warm-repeats", type=int, default=0)
    parser.add_argument("--warm-cache", type=Path)
    parser.add_argument("--scoring-jobs", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--strict-batch", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    repeats = (args.repeats, args.shared_repeats, args.warm_repeats)
    if min(args.workers, args.concurrency) < 1 or min(repeats) < 0 or not any(repeats):
        parser.error("use positive workers and concurrency, and at least one run")
    if args.warm_repeats and not (args.shared_repeats or args.warm_cache):
        parser.error("warm runs need a shared cold run or --warm-cache")
    benchmark(args)
