"""Exercise the combined scoring, index reuse, and review workflow on native shards."""

import argparse
import json
import shutil
import subprocess
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_multisuite_review import (
    BREAKDOWN,
    PROVENANCE,
    RATIO,
    STATS,
    score_jobs,
    suite_options,
)
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import RESERVATION, SUITES, load_output

PROJECTED_COLUMNS = (*PAYLOAD_COLUMNS, STATS)


def git(checkout, *args, check=True):
    return subprocess.run(["git", *args], cwd=checkout, check=check, capture_output=True, text=True)


def audit_heads(checkout, heads, upstream):
    revision = git(checkout, "rev-parse", "HEAD").stdout.strip()
    for commit in (upstream, *heads.values()):
        git(checkout, "merge-base", "--is-ancestor", commit, revision)

    pairs = []
    for (left, left_commit), (right, right_commit) in combinations(heads.items(), 2):
        merge = git(checkout, "merge-tree", "--write-tree", "--name-only", left_commit, right_commit, check=False)
        if merge.returncode not in (0, 1):
            raise RuntimeError(merge.stderr)
        staged = merge.stdout.split("\n\n", maxsplit=1)[0].splitlines()
        assert len(staged[0]) == 40 and bool(staged[1:]) == bool(merge.returncode)
        pairs.append({"left": left, "right": right, "conflicts": staged[1:]})
    return {"upstream_base": upstream, "heads": heads, "combined_revision": revision, "pairwise_merges": pairs}


def index_snapshot(directory):
    return {path.name: sha256(path) for path in sorted(directory.glob("*.bin"))}


def score_and_review(checkout, directory, inputs, refs, cache, workers):
    directory.mkdir()
    jobs = [(f"score-{i:02d}", path, next(iter(refs.values()))) for i, path in enumerate(inputs)]
    options = {**suite_options(refs), "stats_export_columns": list(PAYLOAD_COLUMNS)}
    elapsed, peak, _ = score_jobs(checkout, directory / "jobs", jobs, workers, cache, options, hash_outputs=False)
    paths, scored, retained = load_output(directory / "jobs")
    assert set(scored.column_names) == set(PROJECTED_COLUMNS)
    metrics, queue = review(
        checkout,
        directory,
        "review",
        paths,
        BUDGET,
        RESERVATION,
        unique_id_key="id",
        payload_columns=PAYLOAD_COLUMNS,
    )
    assert len(queue) == BUDGET and len(set(queue["id"].to_pylist())) == BUDGET
    return (
        paths,
        scored,
        retained,
        queue,
        {
            "seconds": elapsed + metrics["seconds"],
            "scoring_seconds": elapsed,
            "review_seconds": metrics["seconds"],
            "peak_scoring_rss_mib": peak,
            "scored_rows": len(scored),
            "retained_rows": len(retained),
            "scored_parquet_bytes": sum(path.stat().st_size for path in paths),
            "scored_parquet_sha256": [sha256(path) for path in paths],
            "review_parquet_sha256": sha256(directory / "review.parquet"),
        },
    )


def review_retried_shard(checkout, directory, paths, expected):
    directory.mkdir()
    retry = directory / "retry.parquet"
    shutil.copyfile(paths[2], retry)
    _, physical = review(
        checkout, directory, "physical", [*paths, retry], BUDGET, RESERVATION, payload_columns=PAYLOAD_COLUMNS
    )
    metrics, keyed = review(
        checkout,
        directory,
        "keyed",
        [*paths, retry],
        BUDGET,
        RESERVATION,
        unique_id_key="id",
        payload_columns=PAYLOAD_COLUMNS,
    )
    assert keyed.equals(expected)
    return {
        "physical_distinct_ids": len(set(physical["id"].to_pylist())),
        "unique_distinct_ids": len(set(keyed["id"].to_pylist())),
        "review_seconds_with_unique_ids": metrics["seconds"],
        "matches_original_ordered_queue": True,
    }


def reject_mixed_scores(checkout, directory, paths, previous_queue):
    directory.mkdir()
    published = directory / "review.parquet"
    shutil.copyfile(previous_queue, published)
    previous_digest = sha256(published)
    try:
        review(checkout, directory, "review", paths, BUDGET, RESERVATION, payload_columns=PAYLOAD_COLUMNS)
    except RuntimeError:
        assert "score provenance differs" in (directory / "review.log").read_text(encoding="utf-8")
    else:
        raise AssertionError("review accepted incompatible score versions")
    assert sha256(published) == previous_digest
    return {"rejected_mixed_provenance": True, "preserved_existing_queue_sha256": previous_digest}


def benchmark(args):
    report = audit_heads(args.checkout, dict(args.head), args.upstream_base)
    inputs = sorted(args.prepared_run.glob("input-*.parquet"))
    assert len(inputs) == 4
    args.output.mkdir(parents=True)
    refs = {}
    for i, name in enumerate(SUITES):
        refs[name] = args.output / f"reference-{i}.jsonl"
        shutil.copyfile(args.prepared_run / f"reference-{i}.jsonl", refs[name])
    cache = args.output / "index-cache"
    references = {name: sha256(path) for name, path in refs.items()}
    cold = score_and_review(args.checkout, args.output / "cold", inputs, refs, cache, args.workers)
    cold_cache = index_snapshot(cache)
    assert len(cold_cache) == len(SUITES) + 1
    warm = score_and_review(args.checkout, args.output / "warm", inputs, refs, cache, args.workers)
    assert cold[1].equals(warm[1]) and cold[2] == warm[2] and cold[3].equals(warm[3])
    assert index_snapshot(cache) == cold_cache

    previous_paths, previous_scores, previous_retained, previous_queue, _ = cold
    assert (len(previous_scores), len(previous_retained)) == (35189, 8701)
    expected = pq.read_table(args.prepared_run / "round-0" / "reserved.parquet")
    assert previous_queue.equals(expected.select(previous_queue.column_names))
    retry = review_retried_shard(args.checkout, args.output / "retry", previous_paths, previous_queue)

    last_shard = pq.read_table(previous_paths[-1])
    row = next(row for row in last_shard.to_pylist() if row[STATS][RATIO] == 0 and len(row["text"]) >= 32)
    changed_ref = refs["gsm8k"]
    replacement = changed_ref.with_suffix(".tmp")
    original = changed_ref.read_bytes()
    replacement.write_bytes(original.rstrip(b"\n") + b"\n" + json.dumps({"text": row["text"]}).encode() + b"\n")
    replacement.replace(changed_ref)
    revised = score_and_review(args.checkout, args.output / "revised", inputs, refs, cache, args.workers)
    updated_cache = index_snapshot(cache)
    assert all(updated_cache[name] == digest for name, digest in cold_cache.items())
    new_names = updated_cache.keys() - cold_cache.keys()
    assert len(new_names) == 2 and sum(name.startswith("benchmark-suite-") for name in new_names) == 1
    new_row = next(new for new in revised[1].to_pylist() if new["id"] == row["id"])
    assert new_row[STATS][BREAKDOWN]["suites"]["gsm8k"]["ratio"] == 1.0
    assert new_row[STATS][PROVENANCE] != row[STATS][PROVENANCE]
    assert row["id"] in previous_retained and row["id"] not in revised[2]
    mixed = reject_mixed_scores(
        args.checkout,
        args.output / "mixed",
        [*previous_paths[:-1], revised[0][-1]],
        args.output / "cold" / "review.parquet",
    )
    report.update(
        {
            "dependencies": cli_dependencies(args.checkout, []),
            "input_sha256": [sha256(path) for path in inputs],
            "original_reference_sha256": references,
            "changed_reference_sha256": sha256(changed_ref),
            "review_budget": BUDGET,
            "scoring_jobs": len(inputs),
            "workers_per_job": args.workers,
            "selected_payload_columns": PROJECTED_COLUMNS,
            "cold": cold[-1],
            "warm": warm[-1],
            "warm_scores_retained_ids_and_queue_equal": True,
            "revised": revised[-1],
            "revised_row_ratio": {"before": row[STATS][RATIO], "after": new_row[STATS][RATIO]},
            "mixed_reference_replay": mixed,
            "retried_shard_replay": retry,
            "initial_index_sha256": cold_cache,
            "new_index_sha256": {name: updated_cache[name] for name in sorted(new_names)},
        }
    )
    (args.output / "current-contamination-stack-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "prepared-run", "output"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--upstream-base", required=True)
    parser.add_argument("--head", action="append", nargs=2, required=True, metavar=("PR", "SHA"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or len(args.head) != len(dict(args.head)):
        parser.error("provide positive workers and distinct PR heads")
    benchmark(args)
