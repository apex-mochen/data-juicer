"""Compare per-job suite merging with shared merged blocks through signed review."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import BUILD_LOG, score_jobs, suite_options
from benchmark_ngram_cli import cli_dependencies, run, sha256
from benchmark_review_suite_reservations import review

MERGE_LOG = "benchmark_contamination_filter merged "
SUITES = ("gsm8k", "paws-x-zh", "qqp")
RESERVATION = {"gsm8k": 64}


def load_output(session):
    paths = sorted(session.glob("score-*/scored.parquet"))
    scored = pa.concat_tables([pq.read_table(path) for path in paths])
    retained = [
        row
        for path in paths
        for row in pq.read_table(path.with_name("retained.parquet"), columns=["id"])["id"].to_pylist()
    ]
    return paths, scored, retained


def prime_cache(checkout, root, source, refs):
    root.mkdir()
    cache = root / "index-cache"
    run(
        checkout,
        root,
        "prime",
        source,
        next(iter(refs.values())),
        cache,
        [],
        1,
        scored_parquet=True,
        scoring_options=suite_options(refs),
    )
    return cache


def run_arm(checkout, session, shards, refs, expected, workers, concurrency, prime, *, scoring_options=None):
    session.mkdir()
    cache = session / "index-cache"
    if prime is not None:
        shutil.copytree(prime, cache, ignore=shutil.ignore_patterns("*.lock"))
    scores_directory = session / "jobs"
    first_ref = next(iter(refs.values()))
    jobs = [(f"score-{i:02}", path, first_ref) for i, path in enumerate(shards)]
    options = {**suite_options(refs), **(scoring_options or {})}
    scoring, rss, metrics = score_jobs(
        checkout, scores_directory, jobs, workers, cache, options, concurrency=concurrency
    )
    paths, scored, retained = load_output(scores_directory)
    merge, queue = review(checkout, session, "reserved", paths, 319, RESERVATION)
    assert scored.equals(expected[0]) and retained == expected[1] and queue.equals(expected[2]), session
    logs = [(path.parent / "cli.log").read_text(encoding="utf-8", errors="replace") for path in paths]
    reference_builds = [log.count(BUILD_LOG) for log in logs]
    blocks = sorted(cache.glob("benchmark-suite-*.bin"))
    return {
        "scoring_seconds": scoring,
        "review_seconds": merge["seconds"],
        "pipeline_seconds": scoring + merge["seconds"],
        "peak_scoring_rss_mib": rss,
        "preparation_seconds_by_job": [job["operator_preparation_seconds"] for job, _ in metrics],
        "reference_builds": sum(reference_builds),
        "reference_builds_by_job": reference_builds,
        "merged_block_builds_logged": sum(log.count(MERGE_LOG) for log in logs),
        "merged_block_cache_bytes": sum(path.stat().st_size for path in blocks),
        "merged_block_cache_sha256": [sha256(path) for path in blocks],
        "queue_sha256": sha256(session / "reserved.parquet"),
    }


def summarize(trials, rows):
    report = {}
    for mode, arms in trials.items():
        report[mode] = {}
        for name, samples in arms.items():
            wall = median(row["pipeline_seconds"] for row in samples)
            report[mode][name] = {
                "median_pipeline_seconds": wall,
                "rows_per_second": rows / wall,
                "median_slowest_job_preparation_seconds": median(
                    max(row["preparation_seconds_by_job"]) for row in samples
                ),
                "peak_scoring_rss_mib": max(row["peak_scoring_rss_mib"] for row in samples),
                "merged_block_cache_bytes": samples[0]["merged_block_cache_bytes"],
            }
    return report


def benchmark(args):
    output = args.output.resolve()
    dataset = args.prepared_run.resolve()
    output.mkdir(parents=True)
    refs = {name: dataset / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    shards = sorted(dataset.glob("input-*.parquet"))
    assert len(shards) == 4 and all(path.is_file() for path in refs.values())
    prior = dataset / "round-0"
    _, scores, retained = load_output(prior)
    expected = scores, retained, pq.read_table(prior / "reserved.parquet")
    assert scores.num_rows == 35189 and expected[2].num_rows == 319

    prime_query = output / "prime.parquet"
    pq.write_table(pq.read_table(shards[0]).slice(0, 8), prime_query)
    checkouts = {"per_job_merge": args.before.resolve(), "shared_merged_block": args.after.resolve()}
    primes = {name: prime_cache(tree, output / f"prime-{name}", prime_query, refs) for name, tree in checkouts.items()}

    trials = {mode: {name: [] for name in checkouts} for mode in ("cold", "warm")}
    for mode, repeats in (("cold", args.cold_repeats), ("warm", args.warm_repeats)):
        for repeat in range(repeats):
            order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
            for name in order:
                tag = f"{mode}-{repeat}-{name}"
                result = run_arm(
                    checkouts[name],
                    output / tag,
                    shards,
                    refs,
                    expected,
                    args.workers,
                    args.concurrency,
                    primes[name] if mode == "warm" else None,
                )
                assert result["reference_builds"] == (0 if mode == "warm" else len(refs)), tag
                if name == "shared_merged_block":
                    assert result["merged_block_builds_logged"] == (0 if mode == "warm" else 1), tag
                    assert len(result["merged_block_cache_sha256"]) == 1, tag
                trials[mode][name].append(result)
                print(
                    f"{tag}: {result['pipeline_seconds']:.3f}s, "
                    f"operator preparation {result['preparation_seconds_by_job']}",
                    flush=True,
                )

    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
            for name, tree in checkouts.items()
        },
        "dependencies": cli_dependencies(checkouts["shared_merged_block"], []),
        "query_rows": scores.num_rows,
        "query_shard_sha256": [sha256(path) for path in shards],
        "reference_sha256_by_suite": {name: sha256(path) for name, path in refs.items()},
        "concurrent_jobs": args.concurrency,
        "workers_per_job": args.workers,
        "retained_rows": len(retained),
        "review_rows": expected[2].num_rows,
        "suite_reservation": RESERVATION,
        "all_scored_and_review_rows_match_prior_replay": True,
        "summary": summarize(trials, scores.num_rows),
        "trials": trials,
    }
    (output / "shared-suite-index-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--cold-repeats", type=int, default=2)
    parser.add_argument("--warm-repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.workers, args.concurrency, args.cold_repeats, args.warm_repeats) < 1:
        parser.error("use positive worker, concurrency, and repeat counts")
    benchmark(args)
