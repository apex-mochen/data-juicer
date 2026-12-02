"""Replay rejected UID checkpoint batches in the Python Ray MinHash operator."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import ray

from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as module


def fixture(work):
    path = work / "input"
    path.mkdir()
    expected = []
    for label in ["bad", "ok"]:
        records = [
            {"id": f"{label}-{i}", "text": label + hashlib.shake_256(f"{label}-{i}".encode()).hexdigest(48)}
            for i in range(512)
        ]
        pq.write_table(pa.Table.from_pylist([row for row in records for _ in range(4)]), path / f"{label}.parquet")
        expected.extend(records)
    return path, expected


def main(work, mode, default_budget):
    work.mkdir()
    path, expected = fixture(work)
    subset = [row for row in expected if row["id"].startswith("ok-")]
    ray.init(address="local", num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
    ctx = ray.data.DataContext.get_current()
    ctx.max_errored_blocks = default_budget
    ctx.execution_options.preserve_order = True
    cases = {}

    def source():
        ds = ray.data.read_parquet(path.as_posix(), override_num_blocks=2)
        ds.context.max_errored_blocks = -1
        return ds

    def reject_upstream(batch):
        if batch["id"][0].as_py().startswith("bad-"):
            raise ValueError("Intentional upstream block failure")
        return batch

    def run_case(name, data, oracle):
        start = perf_counter()
        result = op.run(data)
        output = work / name
        result.write_parquet(output.as_posix())
        # Compare complete fields and identities independently of Ray's task order.
        actual = sorted(pq.read_table(output).to_pylist(), key=lambda row: row["id"])
        assert actual == sorted(oracle, key=lambda row: row["id"]), (len(actual), len(oracle))
        return {
            "rows": len(actual),
            "sha256": hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
            "seconds": perf_counter() - start,
        }

    try:
        op = module.RayBTSMinhashDeduplicator(
            work_dir=str(work),
            tokenization="character",
            window_size=8,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        cases["healthy"] = run_case("healthy", source(), expected)
        root = work / ".tmp" / ray.get_runtime_context().get_job_id()
        seen = set(root.iterdir())
        mapping = ray.data.Dataset.map_batches

        def inject(dataset, fn, *args, **kwargs):
            if getattr(fn, "__name__", None) == "assign_uid":

                def assign_then_fail(batch):
                    with_ids = fn(batch)
                    if batch["id"][0].as_py().startswith("bad-"):
                        raise ValueError("Intentional UID checkpoint failure")
                    return with_ids

                return mapping(dataset, assign_then_fail, *args, **kwargs)
            return mapping(dataset, fn, *args, **kwargs)

        with patch.object(ray.data.Dataset, "map_batches", inject):
            try:
                cases["fault"] = run_case("fault", source(), subset if mode == "before" else expected)
            except Exception as exc:
                if mode != "after" or "Intentional UID checkpoint failure" not in str(exc):
                    raise
                cases["fault"] = {"rejected": True}
        cases["fault"]["published"] = (work / "fault").exists()
        new_paths = set(root.iterdir()) - seen
        cases["fault"]["leftover_files"] = sum(1 for path in new_paths for _ in path.rglob("*.parquet"))
        if mode == "after":
            assert cases["fault"] == {"rejected": True, "published": False, "leftover_files": 0}
        if mode == "before":
            assert cases["fault"]["published"] and cases["fault"]["leftover_files"] > 0
        cases["upstream_skip"] = run_case(
            "upstream", source().map_batches(reject_upstream, batch_format="pyarrow"), subset
        )
        cases["recovery"] = run_case("recovery", source(), expected)
        assert ctx.max_errored_blocks == default_budget
        (work / "results.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cases), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("mode", choices=["before", "after"])
    parser.add_argument("--default-budget", type=int, default=-1)
    args = parser.parse_args()
    main(args.work, args.mode, args.default_budget)
