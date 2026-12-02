"""Replay the native MinHash operator after a recipe selects zero rows."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import ray


def rows():
    seed = [{"id": i, "text": hashlib.sha256(str(i).encode()).hexdigest(), "group": i % 8} for i in range(1024)]
    return seed * 4, seed


def main(work, empty):
    work.mkdir(parents=True)
    input_path = work / "input.parquet"
    items, expected = rows()
    pq.write_table(pa.Table.from_pylist(items), input_path, row_group_size=1024)
    recipe = work / "recipe.yaml"
    export = work / "retained.parquet"
    ops = [
        {"words_num_filter": {"tokenization": False, "min_num": 2 if empty else 1}},
        {
            "ray_bts_minhash_cpp_deduplicator": {
                "tokenization": "character",
                "lowercase": False,
                "window_size": 12,
                "num_permutations": 64,
                "num_bands": 8,
                "num_rows_per_band": 8,
                "union_find_parallel_num": 2,
            }
        },
    ]
    recipe.write_text(
        json.dumps(
            {
                "project_name": "native-minhash-empty-input",
                "dataset": {"configs": [{"type": "local", "path": input_path.as_posix()}]},
                "export_path": export.as_posix(),
                "export_type": "parquet",
                "executor_type": "ray",
                "ray_address": "auto",
                "work_dir": (work / "work").as_posix(),
                "job_id": work.name,
                "override_num_blocks": 4,
                "open_tracer": False,
                "auto_op_parallelism": False,
                "process": ops,
            }
        ),
        encoding="utf-8",
    )
    ray.init(address="local", num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
    try:
        ctx = ray.data.DataContext.get_current()
        ctx.execution_options.preserve_order = True
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        runpy.run_path(sys.argv[0], run_name="__main__")
        partitions = list(export.rglob("*.parquet")) if export.is_dir() else [export] if export.is_file() else []
        actual = [row for file in partitions for row in pq.read_table(file).to_pylist()]
        selected_keys = ("id", "text", "group")
        observed = sorted([{k: row[k] for k in selected_keys} for row in actual], key=lambda row: row["id"])
        assert observed == ([] if empty else expected), "retained rows differ from the fixture"
        print(
            "NATIVE_EMPTY_REPLAY "
            + json.dumps(
                {
                    "input": len(items),
                    "retained": len(actual),
                    "files": len(partitions),
                    "projected_sha256": hashlib.sha256(json.dumps(observed, sort_keys=True).encode()).hexdigest(),
                    "raw_read_order_sha256": hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
                }
            ),
            flush=True,
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--empty", action="store_true")
    args = parser.parse_args()
    main(args.work.resolve(), args.empty)
