"""Compare review queues on native scored shards with deliberate retry overlap."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_multisuite_review import STATS
from benchmark_ngram_cli import cli_dependencies, sha256
from benchmark_review_suite_reservations import queue_outcomes, review

BUDGET = 319
RESERVATIONS = {"gsm8k": 64}
SUITES = ("gsm8k", "paws-x-zh", "qqp")


def compare(before, after, output, shards, expected, known, repeats):
    output.mkdir()
    trials = []
    expected_outcomes = None
    for i in range(repeats):
        session = output / f"pair-{i}"
        session.mkdir()
        order = (False, True) if i % 2 == 0 else (True, False)
        durations = {}
        outcomes = {}
        for unique in order:
            mode = "unique" if unique else "physical"
            metrics, queue = review(
                after if unique else before,
                session,
                mode,
                shards,
                BUDGET,
                RESERVATIONS,
                union_payload_columns=True,
                unique_id_key="id" if unique else None,
            )
            assert len(queue) == BUDGET
            if unique:
                assert queue.equals(expected)
            ids = set(queue["id"].to_pylist())
            outcomes[mode] = {
                "records": len(queue),
                "distinct_ids": len(ids),
                "known_exact_copies_in_queue": len(ids & known),
                **queue_outcomes(queue, SUITES),
            }
            durations[mode] = {
                "review_seconds": metrics["seconds"],
                "peak_review_rss_mib": metrics["peak_process_tree_rss_mib"],
            }
        if expected_outcomes is None:
            expected_outcomes = outcomes
        assert outcomes == expected_outcomes
        trials.append(durations)
        print(
            f"{output.name} pair {i}: {outcomes['physical']['distinct_ids']} physical vs "
            f"{outcomes['unique']['distinct_ids']} unique IDs, "
            f"{durations['physical']['review_seconds']:.3f}s vs {durations['unique']['review_seconds']:.3f}s",
            flush=True,
        )
    return {
        "input_rows": sum(pq.read_metadata(path).num_rows for path in shards),
        "shards": len(shards),
        "outcomes": expected_outcomes,
        "trials": trials,
        "summary": {
            mode: {
                "median_review_seconds": median(row[mode]["review_seconds"] for row in trials),
                "max_peak_review_rss_mib": max(row[mode]["peak_review_rss_mib"] for row in trials),
            }
            for mode in ("physical", "unique")
        },
    }


def benchmark(args):
    before, after = args.before.resolve(), args.after.resolve()
    prepared, output = args.prepared_run.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    original = sorted((prepared / "scoring").glob("score-*/scored.parquet"))
    replicas = sorted((prepared / "replicated").glob("scored-*.parquet"))
    assert len(original) == 4 and len(replicas) == 64
    expected = pq.read_table(prepared / "native" / "pair-0" / "direct.parquet")
    assert len(set(expected["id"].to_pylist())) == BUDGET and len(expected) == BUDGET
    known = set(pq.read_table(args.prepared_query, columns=["id"])["id"].slice(0, 319).to_pylist())
    assert len(known) == 319
    retry = output / "score-02-retry.parquet"
    shutil.copyfile(original[2], retry)
    cases = {"native": original, "one_retried_shard": [*original, retry], "sixteen_copies": replicas}
    control = output / "control"
    control.mkdir()
    _, unkeyed = review(after, control, "current-default", original, BUDGET, RESERVATIONS, union_payload_columns=True)
    assert unkeyed.equals(expected) and STATS in unkeyed.schema.names
    report = {
        "revisions": {
            mode: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for mode, checkout in (("before", before), ("after", after))
        },
        "dependencies": cli_dependencies(after, []),
        "native_shard_sha256": [sha256(path) for path in original],
        "prepared_query_sha256": sha256(args.prepared_query),
        "reference": "native output of the optional payload column benchmark",
        "budget": BUDGET,
        "reservations": RESERVATIONS,
        "matches_native_queue_with_unique_ids": True,
        "cases": {
            name: compare(before, after, output / name, paths, expected, known, args.repeats)
            for name, paths in cases.items()
        },
    }
    (output / "unique-review-ids-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "prepared-query", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("repeat count must be positive")
    benchmark(args)
