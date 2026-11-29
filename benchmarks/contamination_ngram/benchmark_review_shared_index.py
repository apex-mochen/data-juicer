"""Compare repeated index builds with one shared cache for signed review."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, run, sha256
from benchmark_review_provenance_cost import execute, split_input

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
PROVENANCE = "contamination_ratio_provenance"
BUILD_LOG = "benchmark_contamination_filter indexed "


def changed_reference(checkout, output, overlay, workers, original_queue):
    """Use the same cache after replacing a reference without changing its size or mtime."""
    probe = output / "reference-change"
    probe.mkdir()
    first_text, second_text = "abcdefghijklmnop", "qrstuvwxyz012345"
    source = probe / "query.parquet"
    pq.write_table(pa.table({"id": ["first", "second"], "text": [first_text, second_text]}), source)
    reference = probe / "reference.txt"
    reference.write_text(first_text + "\n", encoding="utf-8")
    before_stat = reference.stat()
    cache = probe / "index"
    options = {"record_score_provenance": True}
    run(
        checkout,
        probe,
        "before",
        source,
        reference,
        cache,
        overlay,
        workers,
        scored_parquet=True,
        scoring_options=options,
    )
    (old_index,) = cache.glob("benchmark-ngram-*.bin")

    reference.write_text(second_text + "\n", encoding="utf-8")
    os.utime(reference, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
    after_stat = reference.stat()
    assert (before_stat.st_size, before_stat.st_mtime_ns) == (after_stat.st_size, after_stat.st_mtime_ns)
    run(
        checkout,
        probe,
        "after",
        source,
        reference,
        cache,
        overlay,
        workers,
        scored_parquet=True,
        scoring_options=options,
    )
    (new_index,) = set(cache.glob("benchmark-ngram-*.bin")) - {old_index}

    before = probe / "before" / "scored.parquet"
    after = probe / "after" / "scored.parquet"
    old_scores, new_scores = (pq.read_table(path)[STATS].to_pylist() for path in (before, after))
    assert [row[RATIO] for row in old_scores] == [1.0, 0.0]
    assert [row[RATIO] for row in new_scores] == [0.0, 1.0]
    old_provenance, new_provenance = old_scores[0][PROVENANCE], new_scores[0][PROVENANCE]
    assert old_provenance != new_provenance

    queue = probe / "existing-review.parquet"
    queue.write_bytes(original_queue.read_bytes())
    prior_digest = sha256(queue)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout])}
    result = subprocess.run(
        [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--budget",
            "319",
            "--threshold",
            str(THRESHOLD),
            "--output",
            str(queue),
            "--require-score-provenance",
            "--shards",
            str(before),
            str(after),
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    (probe / "rejected-merge.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    assert result.returncode != 0 and "score provenance differs" in result.stderr
    assert sha256(queue) == prior_digest
    return {
        "reference_size_and_mtime_matched": True,
        "original_scores": [row[RATIO] for row in old_scores],
        "replacement_scores": [row[RATIO] for row in new_scores],
        "distinct_signed_provenance": [old_provenance, new_provenance],
        "index_sha256": [sha256(old_index), sha256(new_index)],
        "mixed_queue_rejected_without_changing_existing_output": True,
    }


def benchmark(args):
    checkout, output = args.checkout.resolve(), args.output.resolve()
    source, reference = args.query.resolve(), args.reference.resolve()
    overlay = [path.resolve() for path in args.pythonpath]
    output.mkdir(parents=True)
    baseline = args.baseline.resolve()
    baseline_shards = sorted(baseline.glob("score-*/scored.parquet"))
    baseline_queue = baseline / "review.parquet"
    expected = [pq.read_table(path) for path in baseline_shards]
    expected_retained = [
        row_id
        for path in baseline_shards
        for row_id in pq.read_table(path.with_name("retained.parquet"), columns=["id"])["id"].to_pylist()
    ]
    review = pq.read_table(baseline_queue)
    if len(baseline_shards) < 2:
        raise ValueError("the baseline must contain multiple scored shards")
    query_rows, shards = split_input(source, output, len(baseline_shards))
    assert sum(table.num_rows for table in expected) == query_rows

    durations = {"rebuild": [], "shared_cache": []}
    for repeat in range(args.repeats):
        order = tuple(durations) if repeat % 2 == 0 else tuple(reversed(durations))
        for name in order:
            tag = f"{repeat}-{name}"
            cache = output / f"{tag}-index" if name == "shared_cache" else None
            metrics, scored, retained, queue = execute(
                checkout, output, tag, True, shards, reference, overlay, args.workers, review.num_rows, cache=cache
            )
            assert retained == expected_retained and pq.read_table(queue).equals(review), tag
            for table, path in zip(expected, scored, strict=True):
                assert pq.read_table(path).equals(table), (tag, path.name)
            builds = [
                BUILD_LOG in (path.parent / "cli.log").read_text(encoding="utf-8", errors="replace") for path in scored
            ]
            assert builds == ([True] * len(shards) if cache is None else [True, *([False] * (len(shards) - 1))]), tag
            metrics["index_builds"] = sum(builds)
            if cache is not None:
                (artifact,) = cache.glob("benchmark-ngram-*.bin")
                metrics.update(index_sha256=sha256(artifact), index_bytes=artifact.stat().st_size)
            durations[name].append(metrics)

    summary = {}
    for name, trials in durations.items():
        seconds = median(trial["seconds"] for trial in trials)
        summary[name] = {
            "median_seconds": seconds,
            "rows_per_second": query_rows / seconds,
            "max_sampled_rss_mib": max(trial["peak_process_tree_rss_mib"] for trial in trials),
            "median_index_preparation_seconds": median(
                sum(job["operator_preparation_seconds"] for job in trial["scoring"]) for trial in trials
            ),
        }
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "dependencies": cli_dependencies(checkout, overlay),
        "query_rows": query_rows,
        "query_sha256": sha256(source),
        "reference_sha256": sha256(reference),
        "input_shard_sha256": [sha256(path) for path in shards],
        "workers_per_job": args.workers,
        "ordered_retained_rows": len(expected_retained),
        "ordered_review_rows": review.num_rows,
        "all_scored_rows_match_baseline": True,
        "summary": summary,
        "trials": durations,
        "changed_reference": changed_reference(checkout, output, overlay, args.workers, baseline_queue),
    }
    (output / "review-shared-index-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("The changed reference rebuilt the cache and failed strict merge without replacing the queue.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "query", "reference", "baseline", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.repeats) < 1:
        parser.error("workers and repeats must be positive")
    benchmark(args)
