"""Run the exact three-PR integration against the established three-suite fixture."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from benchmark_multisuite_review import BREAKDOWN, PROVENANCE, STATS, score_jobs, suite_options
from benchmark_ngram_cli import cli_dependencies, measure_cli, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_shard_manifest import REVIEW, review_command
from benchmark_review_suite_reservations import ranked_oracle
from benchmark_shared_suite_index import RESERVATION, SUITES

INTEGRATION_HEAD = "08b33e1dae957bdd1c64b6d01e7f38e4431b8ea4"
ORACLE_HEAD = "385cc648140abf4c708379756bf0fd19410cebed"
HEADS = {
    "main": "be927387b2455e003ee7d5078485e34de81fbc0c",
    "1277": "a6a8a928bbb6e23f8cd2bc6876eb357db102ddc1",
    "1279": "71da467994997b069e8442d49cf7042c0beb5dab",
    "1286": "fd5fbfb2eb5d0c1c5f0e89e40c3a606bd71603ba",
}


def read_score_tables(root):
    scores = [pq.read_table(path) for path in sorted(root.glob("score-*/scored.parquet"))]
    assert len(scores) == 4
    return pa.concat_tables(scores)


def read_retained_ids(root):
    return [
        row
        for path in sorted(root.glob("score-*/retained.parquet"))
        for row in pq.read_table(path, columns=["id"])["id"].to_pylist()
    ]


def rows_without_pipeline_signatures(table):
    rows = table.to_pylist()
    for row in rows:
        stats = row[STATS]
        del stats[PROVENANCE]
        del stats[BREAKDOWN]["signature"]
    return rows


def cache_state(cache):
    return {path.name: [sha256(path), path.stat().st_mtime_ns] for path in sorted(cache.glob("*.bin"))}


def validate_fixture(prepared, oracle):
    prior = json.loads((oracle / "current-contamination-stack-results.json").read_text(encoding="utf-8"))
    assert prior["combined_revision"] == ORACLE_HEAD
    inputs = sorted(prepared.glob("input-*.parquet"))
    references = {name: prepared / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    assert [sha256(path) for path in inputs] == prior["input_sha256"]
    assert {name: sha256(path) for name, path in references.items()} == prior["original_reference_sha256"]
    old_score = read_score_tables(oracle / "cold" / "jobs")
    old_queue = pq.read_table(oracle / "cold" / "review.parquet")
    old_keep = read_retained_ids(oracle / "cold" / "jobs")
    old_ids = old_score["id"].to_pylist()
    assert len(old_ids) == len(set(old_ids)) == 35189
    assert len(old_keep) == 8701 and len(old_queue) == BUDGET == 319
    selected = ranked_oracle(old_score[STATS].to_pylist(), BUDGET, RESERVATION)
    assert old_queue["id"].to_pylist() == [old_ids[index] for index in selected]
    return prior, inputs, references, old_score, old_keep, old_queue


def audit_checkout(checkout):
    for head in HEADS.values():
        subprocess.run(["git", "-C", str(checkout), "merge-base", "--is-ancestor", head, "HEAD"], check=True)
    status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True).strip()
    assert not status, status
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert revision == INTEGRATION_HEAD, revision
    return revision


def run_manifest_review(checkout, output, score_paths):
    environment = {**os.environ, "PYTHONPATH": str(checkout)}
    manifest = output / "score-shards.json"
    direct = ["--shards", *map(str, score_paths)]
    created = measure_cli(
        [*REVIEW, *direct, "--write-shard-manifest", str(manifest)],
        checkout,
        environment,
        output / "manifest.log",
    )
    queue = output / "review.parquet"
    reviewed = measure_cli(
        review_command(queue, ["--shard-manifest", str(manifest)]),
        checkout,
        environment,
        output / "review.log",
    )
    return created, reviewed, manifest, queue


def one_session(checkout, workspace, tag, inputs, refs, cache, old_score, old_retained, old_queue):
    jobs = workspace / "jobs"
    options = {**suite_options(refs), "stats_export_columns": list(PAYLOAD_COLUMNS)}
    source = next(iter(refs.values()))
    specs = [(f"score-{i:02d}", path, source) for i, path in enumerate(inputs)]
    workspace.mkdir()
    score_seconds, peak_rss, metrics = score_jobs(checkout, jobs, specs, 2, cache, options, hash_outputs=False)
    scored_paths = sorted(jobs.glob("score-*/scored.parquet"))
    created, reviewed, manifest, queue_path = run_manifest_review(checkout, workspace, scored_paths)
    scored = read_score_tables(jobs)
    retained = [row for _, kept in metrics for row in kept]
    queue = pq.read_table(queue_path)
    assert len(scored) == 35189 and retained == old_retained
    assert scored.schema.equals(old_score.schema, check_metadata=False)
    assert rows_without_pipeline_signatures(scored) == rows_without_pipeline_signatures(old_score)
    assert len(queue) == BUDGET and queue["id"].to_pylist() == old_queue["id"].to_pylist()
    assert rows_without_pipeline_signatures(queue) == rows_without_pipeline_signatures(old_queue)
    ranks = ranked_oracle(scored[STATS].to_pylist(), BUDGET, RESERVATION)
    assert queue.select(scored.column_names).equals(scored.take(ranks))
    signatures = {row[PROVENANCE] for row in scored[STATS].to_pylist()}
    (signature,) = signatures
    assert re.fullmatch(r"[0-9a-f]{64}", signature)
    assert {row[BREAKDOWN]["signature"] for row in scored[STATS].to_pylist()} == signatures
    seconds = score_seconds + created["seconds"] + reviewed["seconds"]
    metrics = {
        "tag": tag,
        "scoring_seconds": score_seconds,
        "manifest_seconds": created["seconds"],
        "review_seconds": reviewed["seconds"],
        "score_manifest_review_seconds": seconds,
        "end_to_end_rows_per_second": len(scored) / seconds,
        "peak_scoring_process_tree_rss_mib": peak_rss,
        "scored_rows": len(scored),
        "retained_rows": len(retained),
        "review_rows": len(queue),
        "native_scoring_jobs": 4,
        "workers_per_job": 2,
        "same_ordered_scores_as_prior_three_suite_replay": True,
        "same_ordered_retained_ids_as_prior_three_suite_replay": True,
        "same_ordered_review_records_and_scores_as_prior_three_suite_replay": True,
        "new_queue_matches_independent_quota_ranking": True,
        "score_provenance": signature,
        "manifest_sha256": sha256(manifest),
        "scored_sha256": [sha256(path) for path in scored_paths],
        "retained_sha256": [sha256(path) for path in sorted(jobs.glob("score-*/retained.parquet"))],
        "review_sha256": sha256(queue_path),
        "score_schema_same_as_prior": scored.schema.equals(old_score.schema, check_metadata=False),
        "full_scores_including_provenance_match_prior": scored.equals(old_score),
    }
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main(checkout, output, prepared, oracle):
    prior, inputs, refs, old_score, old_retained, old_queue = validate_fixture(prepared, oracle)
    if checkout is None:
        print("Validated source and prior independent 35,189-row/319-queue oracle", flush=True)
        return
    integration = audit_checkout(checkout)
    output.mkdir()
    cache = output / "shared-v2-index"
    base = {
        "integration_head": integration,
        "exact_heads": HEADS,
        "oracle_revision": ORACLE_HEAD,
        "dependencies": cli_dependencies(checkout, []),
        "query_sha256": prior["input_sha256"],
        "references_sha256": prior["original_reference_sha256"],
        "review_budget": BUDGET,
        "suite_reservation": RESERVATION,
    }
    cold = one_session(checkout, output / "cold", "cold", inputs, refs, cache, old_score, old_retained, old_queue)
    result = dict(base, cold=cold)
    (output / "partial.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    frozen = cache_state(cache)
    assert sum(name.startswith("benchmark-ngram-") for name in frozen) == len(refs), frozen
    warm = one_session(checkout, output / "warm", "warm", inputs, refs, cache, old_score, old_retained, old_queue)
    assert frozen == cache_state(cache)
    for key in ("scored_sha256", "retained_sha256", "manifest_sha256", "review_sha256", "score_provenance"):
        assert result["cold"][key] == warm[key], key
    result.update(warm=warm, cache_entries=frozen, cold_warm_scores_retained_and_reviews_byte_identical=True)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-run", type=Path, required=True)
    parser.add_argument("--recorded-oracle", type=Path, required=True)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-fixture-only", action="store_true")
    args = parser.parse_args()
    if args.validate_fixture_only:
        main(None, None, args.prepared_run.resolve(), args.recorded_oracle.resolve())
    else:
        if args.checkout is None or args.output is None:
            parser.error("--checkout and --output are required for a replay")
        main(
            args.checkout.resolve(), args.output.resolve(), args.prepared_run.resolve(), args.recorded_oracle.resolve()
        )
