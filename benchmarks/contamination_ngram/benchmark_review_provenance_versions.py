"""Compare Data-Juicer scoring and native exports with two Datasets writers."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, measure_cli, sha256
from benchmark_review_provenance_cost import execute, split_input
from probe_review_provenance_encoding import PROVENANCE_PATH

EXPORT = """
import sys
from pathlib import Path
from datasets import Dataset
from data_juicer.core.exporter import Exporter

output, *shards = map(Path, sys.argv[1:])
for i, source in enumerate(shards):
    target = output / f"part-{i:02}.parquet"
    dataset = Dataset.from_parquet(str(source), keep_in_memory=True)
    Exporter(str(target)).export_compute_stats(dataset, str(target))
"""


def digest_encoding(paths):
    metadata = []
    for path in paths:
        with pq.ParquetFile(path) as source:
            for index in range(source.num_row_groups):
                group = source.metadata.row_group(index)
                columns = [group.column(i) for i in range(group.num_columns)]
                (digest,) = [col for col in columns if col.path_in_schema == PROVENANCE_PATH]
                metadata.append((digest.compression, digest.has_dictionary_page, digest.total_compressed_size))
    return {
        "codecs": sorted({codec for codec, _, _ in metadata}),
        "dictionary_row_groups": sum(encoded for _, encoded, _ in metadata),
        "row_groups": len(metadata),
        "provenance_column_bytes": sum(size for _, _, size in metadata),
    }


def benchmark(args):
    checkout, output = args.checkout.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    source = args.scored_run.resolve() / "0-strict"
    shards = sorted(source.glob("score-*/scored.parquet"))
    if not shards:
        raise ValueError("expected scored shards from a completed strict run")
    original = [pq.read_table(path) for path in shards]
    expected_queue = pq.read_table(source / "review.parquet")
    query_rows = sum(table.num_rows for table in original)
    scoring = args.query is not None
    if scoring:
        query, reference = args.query.resolve(), args.reference.resolve()
        rows, scoring_shards = split_input(query, output, len(shards))
        assert rows == query_rows
        expected_retained = [
            row_id
            for shard in shards
            for row_id in pq.read_table(shard.with_name("retained.parquet"), columns=["id"])["id"].to_pylist()
        ]
    base = [path.resolve() for path in args.base_pythonpath]
    variants = {
        "locked_writer": (base, "4.8.4", "UNCOMPRESSED", False),
        "nested_writer": ([path.resolve() for path in args.nested_pythonpath] + base, "5.1.0", "SNAPPY", True),
    }

    def environment(overlay):
        return {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout])}

    def merge(name, parts, env):
        destination = output / f"{name}-review.parquet"
        command = [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--budget",
            str(expected_queue.num_rows),
            "--threshold",
            str(THRESHOLD),
            "--output",
            str(destination),
            "--require-score-provenance",
            "--shards",
            *map(str, parts),
        ]
        metrics = measure_cli(command, checkout, env, output / f"{name}-merge.log")
        assert pq.read_table(destination).equals(expected_queue), name
        return metrics

    arms = {}
    outputs = {}
    for name, (overlay, expected_version, codec, dictionary) in variants.items():
        deps = cli_dependencies(
            checkout, overlay, ("datasets", "numpy", "psutil", "pyarrow", "dill", "multiprocess", "huggingface-hub")
        )
        assert deps["datasets"] == expected_version, deps
        env = environment(overlay)
        if scoring:
            metrics, outputs[name], retained, review = execute(
                checkout, output, name, True, scoring_shards, reference, overlay, args.workers, expected_queue.num_rows
            )
            assert retained == expected_retained, name
            assert pq.read_table(review).equals(expected_queue), name
            measurements = {"scoring_and_review": metrics}
        else:
            destination = output / name
            destination.mkdir()
            command = [sys.executable, "-c", EXPORT, str(destination), *map(str, shards)]
            metrics = measure_cli(command, checkout, env, output / f"{name}-export.log")
            outputs[name] = sorted(destination.glob("part-*.parquet"))
            measurements = {"native_export": metrics, "strict_review": merge(name, outputs[name], env)}
        for expected, current in zip(original, outputs[name], strict=True):
            assert pq.read_table(current).equals(expected), current
        encoding = digest_encoding(outputs[name])
        assert encoding["codecs"] == [codec], name
        assert encoding["dictionary_row_groups"] == (encoding["row_groups"] if dictionary else 0), name
        arms[name] = {
            "dependencies": deps,
            **measurements,
            "scored_bytes": sum(path.stat().st_size for path in outputs[name]),
            **encoding,
        }

    # Preserve input order while alternating the physical Parquet encodings.
    mixed = [
        pair[index % 2]
        for index, pair in enumerate(zip(outputs["locked_writer"], outputs["nested_writer"], strict=True))
    ]
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "input_shard_sha256": [sha256(path) for path in shards],
        "rows_with_matching_payload_scores_counts_and_provenance": query_rows,
        "ordered_review_records": expected_queue.num_rows,
        "mixed_encoding_merge": merge("mixed", mixed, environment(base)),
        "writer_runs": arms,
    }
    report_name = "review-provenance-writer-results.json"
    if scoring:
        report.update(
            workers_per_job=args.workers,
            query_sha256=sha256(query),
            reference_sha256=sha256(reference),
            scored_input_shard_sha256=[sha256(path) for path in scoring_shards],
            ordered_retained_rows=len(expected_retained),
        )
        report_name = "review-provenance-rescore-results.json"
    (output / report_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "scored-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--base-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--nested-pythonpath", type=Path, action="append", required=True)
    parser.add_argument("--query", type=Path, help="Unscored query Parquet for full CLI replay")
    parser.add_argument("--reference", type=Path, help="Reference JSONL for full CLI replay")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (args.query is None) != (args.reference is None) or args.workers < 1:
        parser.error("provide query and reference together and use at least one worker")
    benchmark(args)
