"""Replay independent scoring jobs and verify review queue provenance checks."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from benchmark_ngram_cli import THRESHOLD, cli_dependencies, measure_cli, run, sha256

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"
PROVENANCE = f"{RATIO}_provenance"


def scores(path):
    with pq.ParquetFile(path) as source:
        table = source.read(columns=["id", f"{STATS}.{RATIO}", f"{STATS}.{COUNT}"])
    stats = table[STATS]
    return table["id"], pc.struct_field(stats, [RATIO]), pc.struct_field(stats, [COUNT])


def benchmark(args):
    checkout = args.checkout.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True)
    overlay = [path.resolve() for path in args.pythonpath]
    ranked = args.ranked_run.resolve()
    legacy = args.legacy_run.resolve()
    index = args.index_run.resolve()
    reference = index / "reference.jsonl"
    metadata = json.loads((ranked / "ranked-trace-results.json").read_text(encoding="utf-8"))
    index_metadata = json.loads((index / "results.json").read_text(encoding="utf-8"))
    budget = metadata["trace_budget"]
    assert sha256(reference) == index_metadata["reference_sha256"]
    sources = sorted(ranked.glob("part-*.parquet"))
    legacy_shards = sorted(legacy.glob("score-*/scored.parquet"))
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(item) for item in [*overlay, checkout])}

    def score(tag, source, ref, **settings):
        metrics, kept = run(
            checkout,
            root,
            tag,
            source,
            ref,
            None,
            overlay,
            2,
            scored_parquet=True,
            scoring_options={"record_score_provenance": True, **settings},
        )
        path = root / tag / "scored.parquet"
        with pq.ParquetFile(path) as source:
            stats = source.read(columns=[f"{STATS}.{PROVENANCE}"])[STATS]
        digests = pc.unique(pc.struct_field(stats, [PROVENANCE])).to_pylist()
        assert len(digests) == 1 and digests[0] is not None, tag
        metrics.update(retained_rows=len(kept), score_provenance=digests[0])
        return path, metrics

    compatible = []
    for ordinal, (source, expected, previous) in enumerate(
        zip(sources, metadata["shards"], legacy_shards, strict=True)
    ):
        assert sha256(source) == expected["sha256"]
        shard, metrics = score(f"scored-{ordinal:02}", source, reference)
        assert metrics["scored_rows"] == expected["rows"]
        assert all(current.equals(old) for current, old in zip(scores(shard), scores(previous), strict=True))
        compatible.append((shard, metrics))
    query_rows = sum(metrics["scored_rows"] for _, metrics in compatible)
    assert query_rows == metadata["query_rows"]
    destination = root / "review.parquet"

    def merge(tag, shards, expected_error=None):
        log_path = root / f"{tag}.log"
        command = [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--budget",
            str(budget),
            "--threshold",
            str(THRESHOLD),
            "--output",
            str(destination),
            "--require-score-provenance",
            "--shards",
            *map(str, shards),
        ]
        try:
            metrics = measure_cli(command, checkout, environment, log_path)
        except RuntimeError:
            if expected_error is None or expected_error not in log_path.read_text(encoding="utf-8"):
                raise
            return
        assert expected_error is None, (tag, expected_error)
        return metrics

    merge_metrics = merge("matching", [path for path, _ in compatible])
    sample = pq.read_table(destination).to_pylist()
    for row in sample:
        row[STATS].pop(PROVENANCE)
    assert len(sample) == budget
    assert sample == pq.read_table(legacy / "projected_selection-0" / "review.parquet").to_pylist()
    original_output = sha256(destination)

    small_input = root / "probe.parquet"
    with pq.ParquetFile(sources[0]) as source:
        pq.write_table(pa.Table.from_batches([next(source.iter_batches(batch_size=256))]), small_input)
    different_reference = root / "different-reference.jsonl"
    with reference.open("rb") as stream:
        different_reference.write_bytes(stream.readline())
    bad_ref, bad_ref_metrics = score("different-reference", small_input, different_reference)
    bad_normalization, bad_normalization_metrics = score("different-lowercase", small_input, reference, lowercase=False)
    first = compatible[0][0]
    rejections = {}
    for tag, shards, error in (
        ("different-reference", [first, bad_ref], "score provenance differs"),
        ("different-lowercase", [first, bad_normalization], "score provenance differs"),
        ("legacy-with-strict-check", legacy_shards, "missing score provenance field"),
    ):
        merge(tag, shards, expected_error=error)
        assert sha256(destination) == original_output, tag
        rejections[tag] = {"error": error, "existing_output_unchanged": True}

    score_seconds = sum(metrics["seconds"] for _, metrics in compatible)
    total_seconds = score_seconds + merge_metrics["seconds"]
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": cli_dependencies(checkout, overlay),
        "query_rows": query_rows,
        "reference_rows": metadata["reference_rows"],
        "reference_sha256": index_metadata["reference_sha256"],
        "input_shards": metadata["shards"],
        "scoring_workers_per_job": 2,
        "matching_shards": [metrics for _, metrics in compatible],
        "matching_queue_rows": len(sample),
        "all_row_scores_match_legacy": True,
        "queue_payload_and_order_match_legacy_without_provenance_field": True,
        "serial_scoring_seconds": score_seconds,
        "queue_merge": merge_metrics,
        "serial_scoring_and_queue_merge_seconds": total_seconds,
        "rows_per_second": query_rows / total_seconds,
        "rejections": rejections,
        "mismatched_shards": [bad_ref_metrics, bad_normalization_metrics],
    }
    (root / "review-queue-provenance-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Matched {query_rows:,} row scores and all {len(sample)} selected records. {len(rejections)} rejections passed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "ranked-run", "index-run", "legacy-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    benchmark(parser.parse_args())
