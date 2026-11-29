"""Compare full and projected review queues on the same scored Parquet shards."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import STATS
from benchmark_ngram_cli import SEED, cli_dependencies, sha256
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import RESERVATION

BUDGET = 319
PAYLOAD_COLUMNS = ("id", "text")
SYNTHETIC_COLUMN = "benchmark_attachment"


def add_attachments(inputs, directory, size, *, fixed_width=True):
    """Add reproducible opaque payload bytes while preserving the source row groups."""
    directory.mkdir()
    random = np.random.default_rng(SEED)
    outputs = []
    for index, path in enumerate(inputs):
        target = directory / f"scored-{index:02d}.parquet"
        attachment_type = pa.binary(size) if fixed_width else pa.binary()
        with pq.ParquetFile(path) as source:
            schema = source.schema_arrow.append(pa.field(SYNTHETIC_COLUMN, attachment_type))
            with pq.ParquetWriter(target, schema) as writer:
                for row_group in range(source.num_row_groups):
                    table = source.read_row_group(row_group)
                    buffers = [None]
                    if not fixed_width:
                        buffers.append(pa.py_buffer(np.arange(len(table) + 1, dtype=np.int32) * size))
                    buffers.append(pa.py_buffer(random.bytes(len(table) * size)))
                    payload = pa.Array.from_buffers(attachment_type, len(table), buffers)
                    writer.write_table(table.append_column(SYNTHETIC_COLUMN, payload), row_group_size=len(table))
        outputs.append(target)
    return outputs


def measure(before, after, directory, shards, repeats, expected):
    directory.mkdir()
    trials = {"full": [], "projected": []}
    columns = [name for name in pq.read_schema(shards[0]).names if name in (*PAYLOAD_COLUMNS, STATS)]
    for repeat in range(repeats):
        order = ("full", "projected") if repeat % 2 == 0 else ("projected", "full")
        pair = directory / f"pair-{repeat}"
        pair.mkdir()
        for mode in order:
            projected = mode == "projected"
            metrics, queue = review(
                after if projected else before,
                pair,
                mode,
                shards,
                BUDGET,
                RESERVATION,
                payload_columns=PAYLOAD_COLUMNS if projected else None,
            )
            assert queue.num_rows == BUDGET
            if projected:
                assert queue.schema.names == columns
            shortlist = queue.select(columns)
            if expected is None:
                expected = shortlist
            assert shortlist.equals(expected)
            metrics["queue_bytes"] = (pair / f"{mode}.parquet").stat().st_size
            trials[mode].append(metrics)
        print(
            f"{directory.name} pair {repeat + 1}: "
            f"{trials['full'][-1]['seconds']:.3f}s full, {trials['projected'][-1]['seconds']:.3f}s projected",
            flush=True,
        )
    rows = sum(pq.read_metadata(path).num_rows for path in shards)
    return {
        "scored_rows": rows,
        "scored_bytes": sum(path.stat().st_size for path in shards),
        "identical_ordered_requested_columns_and_scores": True,
        "trials": trials,
        "summary": {
            name: {
                "median_seconds": (seconds := median(trial["seconds"] for trial in samples)),
                "scored_rows_per_second": rows / seconds,
                "max_peak_rss_mib": max(trial["peak_process_tree_rss_mib"] for trial in samples),
                "queue_bytes": samples[0]["queue_bytes"],
            }
            for name, samples in trials.items()
        },
    }, expected


def benchmark(args):
    before, after = args.before.resolve(), args.after.resolve()
    outputs = args.output.resolve()
    outputs.mkdir(parents=True)
    inputs = sorted(args.scored_run.resolve().glob("score-*/scored.parquet"))
    if len(inputs) != 4:
        raise ValueError("expected four scored outputs from the signed suite replay")
    wide = add_attachments(inputs, outputs / "scored-wide", args.bytes_per_row)
    narrow_result, expected = measure(before, after, outputs / "narrow", inputs, args.repeats, None)
    wide_result, _ = measure(before, after, outputs / "wide", wide, args.repeats, expected)
    report = {
        "revisions": {
            label: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for label, path in (("baseline", before), ("candidate", after))
        },
        "dependencies": cli_dependencies(after, []),
        "input_sha256": [sha256(path) for path in inputs],
        "wide_input_sha256": [sha256(path) for path in wide],
        "payload_fields": [*PAYLOAD_COLUMNS, STATS],
        "synthetic_attachment_bytes_per_row": args.bytes_per_row,
        "budget": BUDGET,
        "suite_reservations": RESERVATION,
        "narrow": narrow_result,
        "wide": wide_result,
    }
    (outputs / "review-payload-projection-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "scored-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--bytes-per-row", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.bytes_per_row < 1 or args.repeats < 1:
        parser.error("use a positive payload width and repeat count")
    benchmark(args)
