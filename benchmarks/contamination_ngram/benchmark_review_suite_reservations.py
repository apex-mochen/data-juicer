"""Replay signed scoring and allocate a fixed review budget across real reference sources."""

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import (
    BREAKDOWN,
    COUNT,
    RATIO,
    STATS,
    known_copies,
    score_jobs,
    suite_options,
)
from benchmark_ngram_cli import SEED, THRESHOLD, cli_dependencies, measure_cli, sha256
from benchmark_review_provenance_cost import split_input


def source_suites(corpus, query_rows, reference, output):
    corpus_rows = pq.read_table(corpus, columns=["domain", "text"]).to_pylist()
    random.Random(SEED).shuffle(corpus_rows)
    references = corpus_rows[query_rows:]
    domains = Counter(row["domain"] for row in references)
    paths = {name: output / f"reference-{i}.jsonl" for i, name in enumerate(sorted(domains))}
    with ExitStack() as stack:
        writers = {name: stack.enter_context(path.open("wb")) for name, path in paths.items()}
        expected = stack.enter_context(reference.open("rb"))
        for row, line in zip(references, expected, strict=True):
            assert row["text"] == json.loads(line)["text"]
            writers[row["domain"]].write(line)
    return paths, domains


def review(
    checkout,
    session,
    tag,
    shards,
    budget,
    reservations,
    *,
    union_payload_columns=False,
    unique_id_key=None,
    payload_columns=None,
    use_manifests=False,
    threshold=THRESHOLD,
    group_key=None,
    group_reservations=None,
):
    output = session / f"{tag}.parquet"
    command = [
        sys.executable,
        "tools/postprocess/contamination_review.py",
        "--shard-manifest" if use_manifests else "--shards",
        *map(str, shards),
        "--budget",
        str(budget),
        "--threshold",
        str(threshold),
        "--output",
        str(output),
        "--require-score-provenance",
    ]
    for name, count in reservations.items():
        command.extend(["--reserve-suite", name, str(count)])
    if group_key is not None:
        command.extend(["--group-key", group_key])
    for name, count in (group_reservations or {}).items():
        command.extend(["--reserve-group", name, str(count)])
    if union_payload_columns:
        command.append("--union-payload-columns")
    if unique_id_key is not None:
        command.extend(["--unique-id-key", unique_id_key])
    for name in payload_columns or ():
        command.extend(["--payload-column", name])
    result = measure_cli(command, checkout, {**os.environ, "PYTHONPATH": str(checkout)}, session / f"{tag}.log")
    return result, pq.read_table(output)


def ranked_oracle(scores, budget, reservations):
    def suite(row, name):
        return scores[row][BREAKDOWN]["suites"][name]

    def global_key(row):
        return -scores[row][RATIO], -scores[row][COUNT], row

    rejected = sorted((i for i, score in enumerate(scores) if score[RATIO] > THRESHOLD), key=global_key)
    selected = set()
    for name, count in reservations.items():
        eligible = (row for row in rejected if suite(row, name)["ratio"] > THRESHOLD)
        ranked = sorted(eligible, key=lambda row: (-suite(row, name)["ratio"], -suite(row, name)["ngram_count"], row))
        selected.update(ranked[:count])
    for row in rejected:
        if len(selected) == budget:
            break
        selected.add(row)
    return sorted(selected, key=global_key)


def queue_outcomes(queue, names):
    scores = queue[STATS].to_pylist()
    return {
        "threshold_matches_by_suite": {
            name: sum(stat[BREAKDOWN]["suites"][name]["ratio"] > THRESHOLD for stat in scores) for name in names
        },
        "perfect_overlap_records": sum(stat[RATIO] == 1.0 for stat in scores),
        "reviewed_domains": dict(Counter(queue["domain"].to_pylist())),
    }


def run_benchmark(args):
    checkout = args.checkout.resolve()
    baseline = args.before.resolve()
    output = args.output.resolve()
    query = args.query.resolve()
    original_reference = args.reference.resolve()
    output.mkdir(parents=True)
    row_count, shards = split_input(query, output, 4)
    refs, sizes = source_suites(args.corpus, row_count, original_reference, output)
    reservation = {"gsm8k": 64}
    modes = {"global": {}, "reserved": reservation}
    expected = None
    results = []
    for repeat in range(args.repeats):
        session = output / f"round-{repeat}"
        jobs = [(f"score-{i:02}", shard, next(iter(refs.values()))) for i, shard in enumerate(shards)]
        scoring_seconds, peak_scoring_rss, score_results = score_jobs(
            checkout,
            session,
            jobs,
            args.workers,
            session / "index-cache",
            suite_options(refs),
            concurrency=args.concurrent_jobs,
        )
        scored_paths = [session / result["tag"] / "scored.parquet" for result, _ in score_results]
        scored = pa.concat_tables([pq.read_table(path) for path in scored_paths])
        retained = [row_id for _, ids in score_results for row_id in ids]
        if expected is None:
            expected = scored, retained
        assert scored.equals(expected[0]) and retained == expected[1]
        scores = scored[STATS].to_pylist()
        order = tuple(modes) if repeat % 2 == 0 else tuple(reversed(modes))
        row = {"scoring_seconds": scoring_seconds, "peak_scoring_rss_mib": peak_scoring_rss}
        base_run, base_queue = review(baseline, session, "previous-global", scored_paths, args.budget, {})
        row["previous_global_review_seconds"] = base_run["seconds"]
        for mode in order:
            review_run, queue = review(checkout, session, mode, scored_paths, args.budget, modes[mode])
            assert len(queue) == args.budget
            assert queue.equals(scored.take(ranked_oracle(scores, args.budget, modes[mode])))
            if mode == "global":
                assert queue.equals(base_queue)
            row[mode] = {
                "review_seconds": review_run["seconds"],
                "pipeline_seconds": scoring_seconds + review_run["seconds"],
                "peak_review_rss_mib": review_run["peak_process_tree_rss_mib"],
                "queue_sha256": sha256(session / f"{mode}.parquet"),
                **queue_outcomes(queue, refs),
            }
            if args.prepared_query is not None:
                row[mode]["known_copies"] = known_copies(
                    args.prepared_query, original_reference, scored, retained, queue, 319
                )
        results.append(row)
        print(
            f"round {repeat}: {scoring_seconds:.3f}s scoring, "
            f"{row['global']['review_seconds']:.3f}s global, {row['reserved']['review_seconds']:.3f}s reserved",
            flush=True,
        )

    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "previous_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=baseline, text=True).strip(),
        "dependencies": cli_dependencies(checkout, []),
        "query_rows": row_count,
        "query_sha256": sha256(query),
        "reference_sha256": sha256(original_reference),
        "corpus_sha256": sha256(args.corpus),
        "reference_counts_by_suite": sizes,
        "review_budget": args.budget,
        "reservation": reservation,
        "workers_per_scoring_job": args.workers,
        "concurrent_jobs": args.concurrent_jobs,
        "retained_rows": len(expected[1]),
        "trials": results,
        "summary": {
            mode: {
                "median_pipeline_seconds": median(row[mode]["pipeline_seconds"] for row in results),
                "median_review_seconds": median(row[mode]["review_seconds"] for row in results),
                "max_peak_review_rss_mib": max(row[mode]["peak_review_rss_mib"] for row in results),
                "outcomes": {
                    key: results[0][mode][key]
                    for key in ("threshold_matches_by_suite", "perfect_overlap_records", "reviewed_domains")
                },
            }
            for mode in modes
        },
    }
    (output / "suite-reservation-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "before", "corpus", "query", "reference", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--prepared-query", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--concurrent-jobs", type=int, default=4)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.workers, args.concurrent_jobs, args.repeats) < 1 or args.budget < 64:
        parser.error("use positive worker, concurrency, and repeat counts and a budget of at least 64")
    run_benchmark(args)
