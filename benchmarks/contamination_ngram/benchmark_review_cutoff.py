"""Measure bounded review selection from signed scored shards through Parquet export."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import RESERVATION

COUNT_CANDIDATES = """
import json
import sys
from tools.postprocess import contamination_review as review

options = json.loads(sys.argv[1])
original_scan = review._scan_scores
counts = {"global": 0, "suite": 0}

def count_candidates(*args, **kwargs):
    for item in original_scan(*args, **kwargs):
        counts["global" if item[0] is None else "suite"] += 1
        yield item

review._scan_scores = count_candidates
result = review.build_review_queue(sys.argv[3:], sys.argv[2], **options)
assert result == options["budget"]
print(json.dumps(counts))
"""


def stage_copies(inputs, directory, copies):
    directory.mkdir()
    paths = []
    for index, source in enumerate(inputs * copies):
        target = directory / f"score-{index:03d}.parquet"
        shutil.copyfile(source, target)
        paths.append(target)
    return paths


def count_candidates(checkout, output, shards, expected):
    options = {
        "budget": BUDGET,
        "threshold": THRESHOLD,
        "require_score_provenance": True,
        "unique_id_key": "id",
        "suite_reservations": RESERVATION,
        "payload_columns": PAYLOAD_COLUMNS,
    }
    result = subprocess.check_output(
        [sys.executable, "-c", COUNT_CANDIDATES, json.dumps(options), str(output), *map(str, shards)],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout)},
        text=True,
    )
    assert pq.read_table(output).equals(expected)
    return json.loads(result)


def compare(checkouts, directory, paths, expected, repeats):
    directory.mkdir()
    trials = {name: [] for name in checkouts}
    for repeat in range(repeats):
        pair = directory / f"pair-{repeat}"
        pair.mkdir()
        order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
        for name in order:
            metrics, queue = review(
                checkouts[name],
                pair,
                name,
                paths,
                BUDGET,
                RESERVATION,
                unique_id_key="id",
                payload_columns=PAYLOAD_COLUMNS,
            )
            assert len(queue) == BUDGET and len(set(queue["id"].to_pylist())) == BUDGET
            if expected is None:
                expected = queue
            assert queue.equals(expected), (name, pair)
            trials[name].append(metrics)
        print(
            f"{len(paths)} shards, pair {repeat + 1}: {trials['baseline'][-1]['seconds']:.3f}s baseline, "
            f"{trials['candidate'][-1]['seconds']:.3f}s cutoff",
            flush=True,
        )
    rows = sum(pq.read_metadata(path).num_rows for path in paths)
    summary = {}
    for name, checkout in checkouts.items():
        seconds = median(trial["seconds"] for trial in trials[name])
        summary[name] = {
            "median_seconds": seconds,
            "input_rows_per_second": rows / seconds,
            "max_peak_process_tree_rss_mib": max(trial["peak_process_tree_rss_mib"] for trial in trials[name]),
            "heap_candidates": count_candidates(checkout, directory / f"count-{name}.parquet", paths, expected),
        }
    return {
        "shards": len(paths),
        "input_rows": rows,
        "same_ordered_queue": True,
        "trials": trials,
        "summary": summary,
    }, expected


def benchmark(args):
    checkouts = {"baseline": args.before, "candidate": args.after}
    sources = sorted(args.scored_run.glob("score-*/scored.parquet"))
    if len(sources) != 4:
        raise ValueError("expected the four scored shards from the signed contamination replay")
    args.output.mkdir(parents=True)
    expected = None
    cases = {}
    for copies in sorted(args.copies):
        paths = sources if copies == 1 else stage_copies(sources, args.output / f"input-{copies}", copies)
        cases[str(copies)], expected = compare(
            checkouts, args.output / f"copies-{copies}", paths, expected, args.repeats
        )
    return {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in checkouts.items()
        },
        "dependencies": cli_dependencies(args.after, []),
        "input_sha256": [sha256(path) for path in sources],
        "budget": BUDGET,
        "suite_reservations": RESERVATION,
        "cases_by_input_copy_count": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "scored-run", "output"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--copies", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.copies) < 1 or len(set(args.copies)) != len(args.copies):
        parser.error("provide a positive repeat count and distinct positive copy counts")
    report = benchmark(args)
    (args.output / "review-cutoff-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
