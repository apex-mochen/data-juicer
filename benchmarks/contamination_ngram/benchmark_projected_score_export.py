"""Replay raw training shards through projected scoring exports and a fixed review queue."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_multisuite_review import STATS, score_jobs, suite_options
from benchmark_ngram_cli import cli_dependencies, sha256
from benchmark_review_payload_projection import (
    BUDGET,
    PAYLOAD_COLUMNS,
    SYNTHETIC_COLUMN,
    add_attachments,
)
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import RESERVATION, SUITES

MODES = ("full", "review_projection", "both_projected")


def replay(args, directory, shards, refs, mode, *, scoring_checkout=None):
    directory.mkdir()
    cache = directory / "index-cache"
    shutil.copytree(args.warm_cache, cache, ignore=shutil.ignore_patterns("*.lock"))
    first_ref = next(iter(refs.values()))
    jobs = [(f"score-{index:02d}", path, first_ref) for index, path in enumerate(shards)]
    options = suite_options(refs)
    project_scores = mode == "both_projected"
    project_review = mode != "full"
    if project_scores:
        options["stats_export_columns"] = list(PAYLOAD_COLUMNS)
    if scoring_checkout is None:
        scoring_checkout = args.after if project_scores else args.before
    work = directory / "jobs"
    elapsed, peak, results = score_jobs(
        scoring_checkout,
        work,
        jobs,
        args.workers,
        cache,
        options,
        concurrency=len(jobs),
        hash_outputs=False,
    )
    exports = [work / f"score-{index:02d}" / "scored.parquet" for index in range(len(shards))]
    metrics, queue = review(
        args.review_checkout,
        directory,
        "review",
        exports,
        BUDGET,
        RESERVATION,
        payload_columns=PAYLOAD_COLUMNS if project_review else None,
    )
    projection = [*PAYLOAD_COLUMNS, STATS]
    scores = [pq.read_table(path, columns=projection) for path in exports]
    for path in exports:
        names = set(pq.read_schema(path).names)
        if project_scores:
            assert names == set(projection), names
        else:
            assert SYNTHETIC_COLUMN in names, names
    assert len(queue) == BUDGET and (SYNTHETIC_COLUMN in queue.schema.names) == (not project_review)
    retained = [seq for _, seq in results]
    retained_sha = [sha256(path.with_name("retained.parquet")) for path in exports]
    return {
        "scoring_seconds": elapsed,
        "review_seconds": metrics["seconds"],
        "pipeline_seconds": elapsed + metrics["seconds"],
        "peak_scoring_rss_mib": peak,
        "peak_review_rss_mib": metrics["peak_process_tree_rss_mib"],
        "scored_parquet_bytes": sum(path.stat().st_size for path in exports),
        "review_parquet_bytes": (directory / "review.parquet").stat().st_size,
        "retained_parquet_sha256": retained_sha,
    }, (scores, retained, retained_sha, queue.select(projection))


def benchmark(args):
    source = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(source) != 4:
        raise ValueError("expected four prepared raw input shards")
    refs = {name: args.prepared_run / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    args.output.mkdir(parents=True)
    shards = source
    if args.bytes_per_row:
        shards = add_attachments(source, args.output / "input", args.bytes_per_row, fixed_width=False)
    modes = ("before", "after") if args.compare_scorers else MODES
    trials = {mode: [] for mode in modes}
    expected = None
    for repeat in range(args.repeats):
        offset = repeat % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            directory = args.output / f"round-{repeat}-{mode}"
            if args.compare_scorers:
                metrics, result = replay(
                    args, directory, shards, refs, "both_projected", scoring_checkout=getattr(args, mode)
                )
            else:
                metrics, result = replay(args, directory, shards, refs, mode)
            if expected is None:
                expected = result
            assert all(left.equals(right) for left, right in zip(result[0], expected[0], strict=True))
            assert result[1:3] == expected[1:3] and result[3].equals(expected[3])
            trials[mode].append(metrics)
            print(
                f"Round {repeat + 1} {mode}: {metrics['pipeline_seconds']:.3f}s "
                f"({metrics['scoring_seconds']:.3f}s score, {metrics['review_seconds']:.3f}s review)",
                flush=True,
            )
    rows = sum(len(table) for table in expected[0])
    summary = {}
    for name, samples in trials.items():
        seconds = median(sample["pipeline_seconds"] for sample in samples)
        summary[name] = {
            key: median(sample[key] for sample in samples)
            for key in ("scoring_seconds", "review_seconds", "pipeline_seconds", "scored_parquet_bytes")
        }
        summary[name]["rows_per_second"] = rows / seconds
    report = {
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in (("before", args.before), ("after", args.after), ("review", args.review_checkout))
        },
        "dependencies": cli_dependencies(args.after, []),
        "input_sha256": [sha256(path) for path in shards],
        "reference_sha256": {name: sha256(path) for name, path in refs.items()},
        "scored_rows": rows,
        "input_bytes": sum(path.stat().st_size for path in shards),
        "retained_rows": sum(map(len, expected[1])),
        "review_rows": BUDGET,
        "suite_reservations": RESERVATION,
        "synthetic_attachment_bytes_per_row": args.bytes_per_row,
        "scoring_workers_per_job": args.workers,
        "scoring_jobs": len(shards),
        "both_arms_project_scored_shards_and_review": args.compare_scorers,
        "equal_ordered_scores_retained_parquet_and_projected_review": True,
        "trials": trials,
        "summary": summary,
    }
    (args.output / "projected-score-export-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "review-checkout", "prepared-run", "warm-cache", "output"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--bytes-per-row", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare-scorers", action="store_true", help="Run both checkouts with the same projections.")
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 1 or args.bytes_per_row < 0:
        parser.error("use positive repeats and workers, and a nonnegative payload width")
    if not args.bytes_per_row and not args.compare_scorers:
        parser.error("zero payload width requires --compare-scorers")
    benchmark(args)
