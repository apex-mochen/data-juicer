"""Validate a full native Data-Juicer MinHash recipe across Ray releases."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import ray


FINEWEB_SHA = "22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928"
ROWS = 1536


def prepare(source, directory):
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == FINEWEB_SHA
    (directory / "input").mkdir()
    first = pq.ParquetFile(source).iter_batches(batch_size=ROWS, columns=["id", "text"])
    original = {
        i: {
            "row_id": i,
            **row,
            "metadata": {
                "modality": "text",
                "payload": hashlib.shake_256(str(i).encode()).hexdigest(8192),
            },
        }
        for i, row in enumerate(next(first).to_pylist())
    }
    assert len(original) == ROWS
    assert len({r["text"] for r in original.values()}) == ROWS
    for shard in range(4):
        # All exact copies of each document are spread across the input shards.
        pq.write_table(pa.Table.from_pylist(list(original.values())), directory / "input" / f"{shard}.parquet")
    return original


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fineweb", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir()
    original = prepare(args.fineweb, root)
    recipe = root / "recipe.json"
    result = root / "dedup.parquet"
    recipe.write_text(
        json.dumps(
            {
                "project_name": "native-minhash-fineweb",
                "dataset": {"configs": [{"type": "local", "path": (root / "input").as_posix()}]},
                "export_path": result.as_posix(),
                "export_type": "parquet",
                "executor_type": "ray",
                "ray_address": "auto",
                "work_dir": (root / "work").as_posix(),
                "job_id": root.name,
                "override_num_blocks": 8,
                "open_tracer": False,
                "auto_op_parallelism": False,
                "process": [
                    {
                        "ray_bts_minhash_cpp_deduplicator": {
                            "tokenization": "character",
                            "lowercase": False,
                            "window_size": 13,
                            "num_permutations": 64,
                            "num_bands": 8,
                            "num_rows_per_band": 8,
                            "union_find_parallel_num": 2,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ray.init(address="local", num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        start = perf_counter()
        runpy.run_path(sys.argv[0], run_name="__main__")
        elapsed = perf_counter() - start
        files = [result] if result.is_file() else sorted(result.rglob("*.parquet"))
        records = [record for file in files for record in pq.read_table(file).to_pylist()]
        ids = [r["row_id"] for r in records]
        assert ids and len(ids) == len(set(ids))
        for record in records:
            assert all(record[key] == value for key, value in original[record["row_id"]].items())
        report = {
            "ray": ray.__version__,
            "pyarrow": pa.__version__,
            "fineweb_sha256": FINEWEB_SHA,
            "input_rows": 4 * len(original),
            "distinct_input_documents": len(original),
            "retained_rows": len(records),
            "files": len(files),
            "records_by_id_sha256": digest(sorted(records, key=lambda r: r["row_id"])),
            "parquet_read_order_sha256": digest(records),
            "recipe_seconds_excluding_cluster_startup": elapsed,
        }
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("FINEWEB_RESULT", json.dumps(report), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
