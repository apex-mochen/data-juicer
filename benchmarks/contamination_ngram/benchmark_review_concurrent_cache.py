"""Compare cold-cache coordination for simultaneously started signed CLI jobs."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow.parquet as pq
from benchmark_ngram_cli import cli_dependencies, run, sha256
from benchmark_review_provenance_cost import merge_review, split_input
from benchmark_review_shared_index import BUILD_LOG, changed_reference


def concurrent_review(checkout, session, shards, reference, overlay, workers, budget):
    session.mkdir()
    cache = session / "shared-index"
    controller = psutil.Process()
    peak = 0
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(shards)) as executor:
        futures = [
            executor.submit(
                run,
                checkout,
                session,
                f"score-{i:02}",
                path,
                reference,
                cache,
                overlay,
                workers,
                scored_parquet=True,
                scoring_options={"record_score_provenance": True},
            )
            for i, path in enumerate(shards)
        ]
        while not all(job.done() for job in futures):
            rss = 0
            for child in controller.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak = max(peak, rss)
            sleep(0.05)
        jobs = [job.result() for job in futures]
    scoring_seconds = perf_counter() - start

    inputs = [session / job["tag"] / "scored.parquet" for job, _ in jobs]
    retained = [row_id for _, row_ids in jobs for row_id in row_ids]
    merge, queue = merge_review(checkout, session, inputs, overlay, budget, signed=True)
    logs = [(path.parent / "cli.log").read_text(encoding="utf-8", errors="replace") for path in inputs]
    (artifact,) = cache.glob("benchmark-ngram-*.bin")
    result = {
        "seconds": scoring_seconds + merge["seconds"],
        "concurrent_scoring_seconds": scoring_seconds,
        "peak_scoring_process_tree_rss_mib": peak / 2**20,
        "index_builds": sum(BUILD_LOG in log for log in logs),
        "cache_publish_warnings": sum(log.count("could not write benchmark index cache") for log in logs),
        "cache_sha256": sha256(artifact),
        "merge": merge,
        "scoring_jobs": [job for job, _ in jobs],
    }
    print(
        f"{session.name}: {result['seconds']:.3f}s, {result['index_builds']} builds, "
        f"{result['peak_scoring_process_tree_rss_mib']:.1f} MiB peak scoring RSS",
        flush=True,
    )
    return result, inputs, retained, queue


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    source, reference = args.query.resolve(), args.reference.resolve()
    overlay = [path.resolve() for path in args.pythonpath]
    baseline = args.baseline.resolve()
    expected_shards = sorted(baseline.glob("score-*/scored.parquet"))
    expected_queue_path = baseline / "review.parquet"
    expected_queue = pq.read_table(expected_queue_path)
    if len(expected_shards) < 2:
        raise ValueError("expected multiple previously scored shards")
    expected_scores = [pq.read_table(path) for path in expected_shards]
    expected_retained = [
        row_id
        for path in expected_shards
        for row_id in pq.read_table(path.with_name("retained.parquet"), columns=["id"])["id"].to_pylist()
    ]
    query_rows, shards = split_input(source, output, len(expected_shards))
    assert sum(table.num_rows for table in expected_scores) == query_rows

    revisions = {"uncoordinated": args.before.resolve(), "coordinated": args.after.resolve()}
    trials = {name: [] for name in revisions}
    for repeat in range(args.repeats):
        order = tuple(revisions) if repeat % 2 == 0 else tuple(reversed(revisions))
        for name in order:
            tag = f"{repeat}-{name}"
            result, scored, retained, queue = concurrent_review(
                revisions[name], output / tag, shards, reference, overlay, args.workers, expected_queue.num_rows
            )
            assert retained == expected_retained and pq.read_table(queue).equals(expected_queue), tag
            assert all(
                pq.read_table(path).equals(table) for path, table in zip(scored, expected_scores, strict=True)
            ), tag
            if name == "coordinated":
                assert result["index_builds"] == 1 and result["cache_publish_warnings"] == 0, tag
            trials[name].append(result)

    assert len({trial["cache_sha256"] for values in trials.values() for trial in values}) == 1
    summary = {}
    for name, values in trials.items():
        seconds = median(trial["seconds"] for trial in values)
        summary[name] = {
            "median_seconds": seconds,
            "rows_per_second": query_rows / seconds,
            "index_builds_by_trial": [trial["index_builds"] for trial in values],
            "max_sampled_scoring_rss_mib": max(trial["peak_scoring_process_tree_rss_mib"] for trial in values),
        }
    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in revisions.items()
        },
        "dependencies": cli_dependencies(revisions["coordinated"], overlay),
        "query_rows": query_rows,
        "query_sha256": sha256(source),
        "reference_sha256": sha256(reference),
        "scoring_jobs": len(shards),
        "workers_per_job": args.workers,
        "ordered_retained_rows": len(expected_retained),
        "ordered_review_rows": expected_queue.num_rows,
        "all_scored_rows_match_baseline": True,
        "summary": summary,
        "trials": trials,
        "changed_reference": changed_reference(
            revisions["coordinated"], output, overlay, args.workers, expected_queue_path
        ),
    }
    (output / "review-concurrent-cache-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "query", "reference", "baseline", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.repeats) < 1:
        parser.error("workers and repeats must be positive")
    benchmark(args)
