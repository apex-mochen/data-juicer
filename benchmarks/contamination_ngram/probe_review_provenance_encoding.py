"""Isolate Parquet dictionary encoding for the provenance field on scored shards."""

import argparse
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD, measure_cli
from benchmark_review_queue_provenance import PROVENANCE, STATS

PROVENANCE_PATH = f"{STATS}.{PROVENANCE}"


def rewrite(scored, destination, encode_digest):
    with pq.ParquetFile(scored) as source:
        example = source.metadata.row_group(0)
        columns = [example.column(index) for index in range(example.num_columns)]
        compression = {
            col.path_in_schema: "NONE" if col.compression == "UNCOMPRESSED" else col.compression for col in columns
        }
        dictionaries = [col.path_in_schema for col in columns if col.has_dictionary_page]
        assert PROVENANCE_PATH in compression and PROVENANCE_PATH not in dictionaries
        if encode_digest:
            dictionaries.append(PROVENANCE_PATH)
        with pq.ParquetWriter(
            destination, source.schema_arrow, compression=compression, use_dictionary=dictionaries
        ) as writer:
            for group in range(source.num_row_groups):
                batch = source.read_row_group(group)
                writer.write_table(batch, row_group_size=batch.num_rows)

    with pq.ParquetFile(destination) as rewritten, pq.ParquetFile(scored) as original:
        assert rewritten.read().equals(original.read()), scored.name
        return sum(
            group.column(index).total_compressed_size
            for group in (rewritten.metadata.row_group(i) for i in range(rewritten.num_row_groups))
            for index in range(group.num_columns)
            if group.column(index).path_in_schema == PROVENANCE_PATH
        )


def probe(args):
    checkout, output = args.checkout.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    session = args.run.resolve() / "0-strict"
    shards = sorted(session.glob("score-*/scored.parquet"))
    if not shards:
        raise ValueError("expected scored shards from a completed strict run")
    expected = pq.read_table(session / "review.parquet")
    overlay = [path.resolve() for path in args.pythonpath]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout])}
    report = {"original_scored_bytes": sum(path.stat().st_size for path in shards), "queue_rows": expected.num_rows}
    for encode_digest in (False, True):
        name = "dictionary" if encode_digest else "plain"
        arm = output / name
        arm.mkdir()
        inputs = [arm / f"part-{index:02}.parquet" for index in range(len(shards))]
        digest_bytes = sum(
            rewrite(source, target, encode_digest) for source, target in zip(shards, inputs, strict=True)
        )
        destination = arm / "review.parquet"
        command = [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--budget",
            str(expected.num_rows),
            "--threshold",
            str(THRESHOLD),
            "--output",
            str(destination),
            "--require-score-provenance",
            "--shards",
            *map(str, inputs),
        ]
        measure_cli(command, checkout, environment, arm / "merge.log")
        assert pq.read_table(destination).equals(expected), name
        report[name] = {
            "scored_bytes": sum(path.stat().st_size for path in inputs),
            "provenance_column_bytes": digest_bytes,
            "all_scored_rows_and_ordered_queue_match_original": True,
        }
    (output / "review-provenance-encoding-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    probe(parser.parse_args())
