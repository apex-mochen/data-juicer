"""Export Parquet filter scores alongside JSONL retained rows and rebuild the review."""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
from benchmark_multisuite_review import STATS, suite_options
from benchmark_ngram_cli import cli_dependencies, measure_cli, read_jsonl, run, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_shard_manifest import REVIEW, review_command
from benchmark_shared_suite_index import RESERVATION, SUITES


def score_mixed(checkout, output, inputs, refs, warm_cache):
    output.mkdir()
    cache = output / "index-cache"
    shutil.copytree(warm_cache, cache, ignore=shutil.ignore_patterns("*.lock"))
    jobs = [(f"score-{i:02d}", path) for i, path in enumerate(inputs)]
    first_reference = next(iter(refs.values()))
    options = {**suite_options(refs), "stats_export_columns": list(PAYLOAD_COLUMNS)}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(
                run,
                checkout,
                output,
                tag,
                path,
                first_reference,
                cache,
                [],
                2,
                scoring_options={**options, "stats_export_path": (output / tag / "scores.parquet").as_posix()},
                hash_outputs=False,
            )
            for tag, path in jobs
        ]
        results = [future.result() for future in futures]
    scores = [output / tag / "scores.parquet" for tag, _ in jobs]
    retained = [output / tag / "retained.jsonl" for tag, _ in jobs]
    return {
        "score_and_export_seconds": perf_counter() - start,
        "score_export_bytes": sum(path.stat().st_size for path in scores),
        "retained_ids": sum(len(ids) for _, ids in results),
        "retained_jsonl_sha256": [sha256(path) for path in retained],
    }, scores


def build_review(checkout, output, shards, expected, *, parquet):
    environment = {**os.environ, "PYTHONPATH": str(checkout)}
    manifest = output / "scores.json"
    record = [*REVIEW, "--shards", *map(str, shards), "--write-shard-manifest", str(manifest)]
    if not parquet:
        result = subprocess.run(record, cwd=checkout, env=environment, capture_output=True, text=True)
        assert result.returncode == 2 and "Parquet magic bytes" in result.stderr and not manifest.exists()
        return {"manifest_exit_code": result.returncode, "manifest_rejected_non_parquet_shards": True}

    creation = measure_cli(record, checkout, environment, output / "manifest.log")
    review = output / "review.parquet"
    review_metrics = measure_cli(
        review_command(review, ["--shard-manifest", str(manifest)]), checkout, environment, output / "review.log"
    )
    table = pq.read_table(review)
    assert table.num_rows == BUDGET and table.equals(expected.select([*PAYLOAD_COLUMNS, STATS]))
    return {
        "manifest_exit_code": 0,
        "manifest_seconds": creation["seconds"],
        "review_seconds": review_metrics["seconds"],
        "same_ordered_review": True,
    }


def benchmark(args):
    args.output.mkdir(parents=True)
    query = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(query) != 4:
        raise ValueError("expected four prepared inputs")
    refs = {name: args.prepared_run / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    expected = pq.read_table(args.expected_queue)
    checkouts = {"before": args.before, "after": args.after}
    trials = {name: [] for name in checkouts}
    for repeat in range(args.repeats):
        order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
        pair = {}
        for arm in order:
            output = args.output / f"pair-{repeat}-{arm}"
            metrics, shards = score_mixed(checkouts[arm], output, query, refs, args.warm_cache)
            parquet = arm == "after"
            if parquet:
                scores = [pq.read_table(path).to_pylist() for path in shards]
            else:
                scores = [read_jsonl(path) for path in shards]
            assert sum(len(rows) for rows in scores) == 35189 and metrics["retained_ids"] == 8701
            metrics.update(build_review(checkouts[arm], output, shards, expected, parquet=parquet))
            trials[arm].append(metrics)
            pair[arm] = scores
        assert pair["before"] == pair["after"]
        assert trials["before"][-1]["retained_jsonl_sha256"] == trials["after"][-1]["retained_jsonl_sha256"]
        print(f"Pair {repeat + 1}: same scores, byte-identical retained JSONL and the complete review", flush=True)
    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in checkouts.items()
        },
        "dependencies": cli_dependencies(args.after, []),
        "input_sha256": [sha256(path) for path in query],
        "reference_sha256": {name: sha256(path) for name, path in refs.items()},
        "expected_queue_sha256": sha256(args.expected_queue),
        "scored_rows": 35189,
        "retained_rows": 8701,
        "review_budget": BUDGET,
        "reservations": RESERVATION,
        "same_ordered_scores_and_retained_content": True,
        "medians": {
            arm: {key: median(run[key] for run in values) for key in ("score_and_export_seconds", "score_export_bytes")}
            for arm, values in trials.items()
        },
        "trials": trials,
    }
    (args.output / "mixed-score-export-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "warm-cache", "output", "expected-queue"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", default=3, type=int)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use a positive repeat count")
    benchmark(args)
