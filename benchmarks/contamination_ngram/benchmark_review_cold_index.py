"""Measure cold reference construction through scoring and strict queue export."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_ngram_cli import cli_dependencies, run, sha256
from benchmark_review_provenance_cost import merge_review
from benchmark_review_shared_index import BUILD_LOG


def replay(checkout, session, query, reference, workers, budget, *, enable_reuse):
    session.mkdir()
    cache = session / "cache"
    score, retained = run(
        checkout,
        session,
        "score",
        query,
        reference,
        cache,
        [],
        workers,
        scored_parquet=True,
        scoring_options={
            "record_score_provenance": True,
            **({"deduplicate_reference_texts": True} if enable_reuse else {}),
        },
    )
    scored = session / "score" / "scored.parquet"
    merge, queue = merge_review(checkout, session, [scored], [], budget, signed=True)
    (index,) = cache.glob("*.bin")
    assert BUILD_LOG in (session / "score" / "cli.log").read_text(encoding="utf-8", errors="replace")
    measured = {
        "pipeline_seconds": score["seconds"] + merge["seconds"],
        "peak_pipeline_process_tree_rss_mib": max(
            score["peak_process_tree_rss_mib"], merge["peak_process_tree_rss_mib"]
        ),
        "index_sha256": sha256(index),
        "index_bytes": index.stat().st_size,
        "score": score,
        "merge": merge,
    }
    print(f"{session.name}: {measured['pipeline_seconds']:.3f}s including review", flush=True)
    return measured, retained, scored, queue


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    query, reference = args.query.resolve(), args.reference.resolve()
    expanded = output / "repeated-reference.jsonl"
    with expanded.open("wb") as combined, reference.open("rb") as source:
        source.seek(-1, 2)
        ends_with_newline = source.read(1) == b"\n"
        for _ in range(args.copies):
            source.seek(0)
            shutil.copyfileobj(source, combined)
            if not ends_with_newline:
                combined.write(b"\n")
    references = {"original": reference, "repeated": expanded}
    if args.repeated_only:
        references = {"repeated": expanded}
    checkouts = {"baseline": args.before.resolve()}
    if args.inplace:
        checkouts["inplace"] = args.inplace.resolve()
    if args.compact:
        checkouts["compact"] = args.compact.resolve()
    if args.reuse_text:
        checkouts["reuse_text"] = args.reuse_text.resolve()
    expected = None
    row_count = pq.read_metadata(query).num_rows
    trials = {name: {variant: [] for variant in checkouts} for name in references}
    cache_hashes = {}
    for repeat in range(args.repeats):
        for name, ref in references.items():
            variants = list(checkouts)
            shift = (args.start_order + repeat) % len(variants)
            for variant in variants[shift:] + variants[:shift]:
                tag = f"{name}-{repeat}-{variant}"
                measured, retained, scores, queue = replay(
                    checkouts[variant],
                    output / tag,
                    query,
                    ref,
                    args.workers,
                    args.budget,
                    enable_reuse=args.enable_reuse_option and variant == "reuse_text",
                )
                scores, queue = pq.read_table(scores), pq.read_table(queue)
                assert scores.num_rows == row_count and queue.num_rows == args.budget, tag
                if expected is None:
                    expected = retained, scores, queue
                expected_retained, expected_scores, expected_queue = expected
                assert (
                    retained == expected_retained and scores.equals(expected_scores) and queue.equals(expected_queue)
                ), tag
                assert measured["index_sha256"] == cache_hashes.setdefault(name, measured["index_sha256"]), tag
                trials[name][variant].append(measured)

    summary = {}
    for name, case in trials.items():
        summary[name] = {}
        for variant, results in case.items():
            full = median(run["pipeline_seconds"] for run in results)
            summary[name][variant] = {
                "median_pipeline_seconds": full,
                "rows_per_second": row_count / full,
                "median_preparation_seconds": median(run["score"]["operator_preparation_seconds"] for run in results),
                "max_sampled_pipeline_rss_mib": max(run["peak_pipeline_process_tree_rss_mib"] for run in results),
            }

    report = {
        "query_rows": row_count,
        "query_sha256": sha256(query),
        "references": {
            name: {"bytes": ref.stat().st_size, "sha256": sha256(ref), "index_sha256": cache_hashes[name]}
            for name, ref in references.items()
        },
        "copies": args.copies,
        "enable_reuse_option": args.enable_reuse_option,
        "retained_rows": len(expected[0]),
        "review_rows": args.budget,
        "all_scored_and_ordered_review_rows_equal": True,
        "workers": args.workers,
        "revisions": {
            variant: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for variant, checkout in checkouts.items()
        },
        "dependencies": cli_dependencies(checkouts["baseline"], []),
        "summary": summary,
        "trials": trials,
    }
    (output / "review-cold-index-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "query", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--inplace", type=Path)
    parser.add_argument("--compact", type=Path)
    parser.add_argument("--reuse-text", type=Path)
    parser.add_argument("--copies", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--start-order", type=int, default=0)
    parser.add_argument("--repeated-only", action="store_true")
    parser.add_argument("--enable-reuse-option", action="store_true")
    args = parser.parse_args()
    if min(args.copies, args.repeats, args.workers, args.budget) < 1:
        parser.error("copies, repeats, workers, and budget must be positive")
    benchmark(args)
