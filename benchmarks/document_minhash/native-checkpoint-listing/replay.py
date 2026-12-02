"""Check snapshot ownership between native Ray MinHash hashing and filtering."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data._internal.datasource.parquet_datasource import ParquetDatasource

from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import RayBTSMinhashCppDeduplicator
from data_juicer.utils.constant import HashKeys


def build(root):
    original = []
    for group in range(2):
        rows = [
            {
                "id": group * 512 + index,
                "text": hashlib.shake_256(f"text-{group}-{index}".encode()).hexdigest(64),
                "payload": hashlib.shake_256(f"payload-{group}-{index}".encode()).hexdigest(128),
            }
            for index in range(512)
        ]
        pq.write_table(pa.Table.from_pylist([row for row in rows for _ in range(4)]), root / f"source-{group}.parquet")
        original.extend(rows)
    return original


def digest(rows):
    values = json.dumps(sorted(rows, key=lambda row: row["id"]), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(values.encode()).hexdigest()


def scenario(root, name, mode):
    root.mkdir()
    original = build(root)
    expected = digest(original)
    job = root / "work"
    record = {"input_rows": 4096, "expected_records": 1024, "expected_sha256": expected}
    dataset = ray.data.read_parquet([str(root / f"source-{i}.parquet") for i in range(2)], override_num_blocks=2)

    class CheckpointMutation(RayBTSMinhashCppDeduplicator):
        def merge(self):
            super().merge()
            path = job / ".tmp" / ray.get_runtime_context().get_job_id()
            (directory,) = list(path.iterdir())
            shards = sorted(directory.glob("*.parquet"))
            assert len(shards) == 2
            record["files_after_hashing"] = len(shards)
            if name == "drop":
                lost = shards[-1]
                ids = {row["id"] for row in pq.read_table(lost, columns=["id"]).to_pylist()}
                record["distinct_records_in_missing_file"] = len(ids)
                lost.rename(root / "removed-fixture-shard.parquet")
            elif name == "add":
                extra = {
                    "id": 2048, "text": "later file outside the committed snapshot", "payload": "late record",
                    HashKeys.uid: (1 << 60) + 19,
                }
                scratch_schema = pq.read_schema(shards[0])
                pq.write_table(pa.Table.from_pylist([extra], schema=scratch_schema), directory / "late.parquet")
            record["files_after_mutation"] = len(list(directory.glob("*.parquet")))

    op = CheckpointMutation(
        work_dir=str(job), tokenization="character", window_size=13,
        num_permutations=32, num_bands=8, num_rows_per_band=4, union_find_parallel_num=2,
    )
    start = perf_counter()
    try:
        output = op.run(dataset)
        # Force the real lazy filter before publishing a local export.
        output = output.materialize()
    except Exception as exc:
        if name != "drop" or mode != "after" or (
            "FileNotFound" not in str(exc) and "does not exist" not in str(exc)
            and "No such file" not in str(exc)
        ):
            raise
        record["outcome"] = "missing_committed_shard_rejected"
        assert not (root / "result").exists()
    else:
        output.write_parquet(str(root / "result"))
        records = pq.read_table(root / "result").to_pylist()
        record.update(outcome="published", retained_rows=len(records), sha256=digest(records))
        if mode == "before" and name == "drop":
            assert 0 < len(records) < 1024
            assert not ({row["id"] for row in records} - {row["id"] for row in original})
        elif mode == "before" and name == "add":
            assert len(records) == 1025 and any(row["id"] == 2048 for row in records)
            assert digest([row for row in records if row["id"] != 2048]) == expected
        else:
            assert len(records) == 1024 and digest(records) == expected, record
    record["seconds"] = perf_counter() - start
    print(name, json.dumps(record), flush=True)
    return record


def main(output, mode):
    output.mkdir()
    ray.init(address="local", num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
    try:
        ctx = ray.data.DataContext.get_current()
        ctx.execution_options.preserve_order = True
        ctx.max_errored_blocks = 0
        scans = []
        read_tasks = ParquetDatasource.get_read_tasks

        def trace_scan(source, *args, **kwargs):
            if source._pq_paths and all("/.tmp/" in str(p).replace("\\", "/") for p in source._pq_paths):
                scans.append({"columns": source.get_current_projection(), "files": len(source._pq_paths)})
            return read_tasks(source, *args, **kwargs)

        runs = {}
        for name in ("healthy", "drop", "add", "recovery"):
            scans.clear()
            with patch.object(ParquetDatasource, "get_read_tasks", trace_scan):
                runs[name] = scenario(output / name, name, mode)
            expected_columns = {"text", HashKeys.uid}
            assert any(set(scan["columns"] or ()) == expected_columns for scan in scans), scans
            runs[name]["checkpoint_read_plans"] = scans[:]
        (output / "results.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("mode", choices=("before", "after"))
    args = p.parse_args()
    main(args.output.resolve(), args.mode)
