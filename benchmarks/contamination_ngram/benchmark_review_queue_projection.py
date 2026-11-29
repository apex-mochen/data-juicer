"""Compare stats-struct and ranking-field projection on narrow and wide scored shards."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark_ngram_cli import cli_dependencies, sha256
from benchmark_review_queue_scale import measure_scenario, replay_shards

STATS = "__dj__stats__"
VECTOR = "auxiliary_quality_vector"
RANK_FIELDS = ["id", f"{STATS}.contamination_ratio", f"{STATS}.contamination_ngram_count"]
SEED = 20261129


def wide_templates(sources, output, width):
    output.mkdir()
    templates = []
    auxiliary_bytes = 0
    for i, source in enumerate(sources):
        destination = output / source.parent.with_suffix(".parquet").name
        generator = np.random.default_rng(SEED + i)
        with pq.ParquetFile(source) as parquet:
            schema = parquet.schema_arrow.remove_metadata()
            stats_index = schema.get_field_index(STATS)
            original_type = schema[stats_index].type
            new_field = pa.field(VECTOR, pa.list_(pa.float32(), width))
            fields = [*original_type, new_field]
            output_schema = schema.set(stats_index, pa.field(STATS, pa.struct(fields)))
            with pq.ParquetWriter(destination, output_schema) as writer:
                for group in range(parquet.num_row_groups):
                    table = parquet.read_row_group(group).replace_schema_metadata(None)
                    values = generator.random(len(table) * width, dtype=np.float32)
                    vector = pa.FixedSizeListArray.from_arrays(pa.array(values), width)
                    stats = table[STATS].combine_chunks()
                    columns = [stats.field(index) for index in range(original_type.num_fields)]
                    augmented = pa.StructArray.from_arrays([*columns, vector], fields=fields, mask=stats.is_null())
                    writer.write_table(table.set_column(stats_index, STATS, augmented))
        metadata = pq.read_metadata(destination)
        for group in range(metadata.num_row_groups):
            row_group = metadata.row_group(group)
            for column in range(row_group.num_columns):
                chunk = row_group.column(column)
                if chunk.path_in_schema.startswith(f"{STATS}.{VECTOR}."):
                    auxiliary_bytes += chunk.total_compressed_size
        templates.append(destination)
    return templates, auxiliary_bytes


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    template = sorted(args.scored_run.resolve().glob("score-*/scored.parquet"))
    original_report = json.loads((args.scored_run / "review-queue-results.json").read_text(encoding="utf-8"))
    for path, expected in zip(template, original_report["scored_shards"], strict=True):
        assert sha256(path) == expected["scored_sha256"]
    wide, auxiliary_bytes = wide_templates(template, output / "wide-templates", args.vector_width)
    inputs = {
        "narrow": replay_shards(template, output / "narrow-shards", args.copies),
        "wide": replay_shards(wide, output / "wide-shards", args.copies),
    }
    checkouts = {"stats_struct": args.before.resolve(), "ranking_leaves": args.after.resolve()}
    overlay = [path.resolve() for path in args.pythonpath]
    scenarios = {
        name: measure_scenario(name, shards, args, output, checkouts, overlay) for name, shards in inputs.items()
    }
    expected_ranks = pq.read_table(output / "narrow-stats_struct-0" / "review.parquet", columns=RANK_FIELDS)
    wide_ranks = pq.read_table(output / "wide-ranking_leaves-0" / "review.parquet", columns=RANK_FIELDS)
    assert wide_ranks.equals(expected_ranks)
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": cli_dependencies(checkouts["ranking_leaves"], overlay),
        "revisions": {
            mode: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for mode, checkout in checkouts.items()
        },
        "budget": args.budget,
        "copies": args.copies,
        "synthetic_vector_width_float32": args.vector_width,
        "synthetic_vector_seed_for_first_shard": SEED,
        "auxiliary_column_compressed_bytes": auxiliary_bytes * args.copies,
        "scenarios": scenarios,
    }
    (output / "projection-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "scored-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--vector-width", type=int, default=128)
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=5)
    benchmark(parser.parse_args())
