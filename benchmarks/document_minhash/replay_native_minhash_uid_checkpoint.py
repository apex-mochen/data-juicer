"""Verify that a native UID-checkpoint failure cannot publish an incomplete export."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines
from replay_native_minhash_skipped_blocks import prepare


def main(work, expect, documents, error_budget, global_budget):
    import ray
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    work.mkdir(parents=True)
    source_path, oracle, sources = prepare(work, documents)
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        ctx = ray.data.DataContext.get_current()
        if global_budget is None:
            global_budget = error_budget
        ctx.max_errored_blocks = global_budget
        source = ray.data.read_parquet(source_path.as_posix(), override_num_blocks=2)
        source.context.max_errored_blocks = error_budget
        operator = native.RayBTSMinhashCppDeduplicator(
            work_dir=str(work),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        checkpoint = work / ".tmp" / ray.get_runtime_context().get_job_id()

        def export(dataset, dest):
            start = perf_counter()
            filtered = operator.run(dataset)
            assert dataset.context.max_errored_blocks == error_budget
            assert filtered.context.max_errored_blocks == error_budget
            filtered.write_parquet((work / dest).as_posix())
            seconds = perf_counter() - start
            rows = sorted(document_lines(pq.read_table(work / dest).to_pylist()))
            return rows, {"seconds": seconds, "rows": len(rows), "sha256": checksum(rows)}

        # Fault only the native UID task, after allocation but before its result reaches the writer.
        map_batches = ray.data.Dataset.map_batches

        def map_failure(dataset, fn, *args, **kwargs):
            if getattr(fn, "__name__", None) == "assign_uid":
                assert source.context.max_errored_blocks == error_budget
                assert ctx.max_errored_blocks == global_budget

                def fail_ids(batch):
                    with_ids = fn(batch)
                    if any(text.as_py().startswith("drop") for text in batch["text"]):
                        raise RuntimeError("Injected UID checkpoint failure after allocation")
                    return with_ids

                return map_batches(dataset, fail_ids, *args, **kwargs)
            return map_batches(dataset, fn, *args, **kwargs)

        actual, normal = export(source, "normal")
        assert actual == oracle
        prior = set(checkpoint.iterdir())
        write_parquet = ray.data.Dataset.write_parquet
        checkpoint_budgets = []

        def observe_checkpoint(dataset, path, *args, **kwargs):
            if ".tmp" in Path(path).parts:
                snapshot = {
                    "input": source.context.max_errored_blocks,
                    "input_logical": source._logical_plan.context.max_errored_blocks,
                    "checkpoint": dataset.context.max_errored_blocks,
                    "global": ctx.max_errored_blocks,
                }
                assert snapshot["input"] == snapshot["input_logical"] == error_budget
                assert snapshot["global"] == global_budget
                checkpoint_budgets.append(snapshot)
            return write_parquet(dataset, path, *args, **kwargs)

        with patch.object(ray.data.Dataset, "map_batches", map_failure), patch.object(
            ray.data.Dataset, "write_parquet", observe_checkpoint
        ):
            try:
                actual, failure = export(source, "fault")
            except Exception as exc:
                if "Injected UID checkpoint failure after allocation" not in str(exc):
                    raise
                assert expect == "reject" and not (work / "fault").exists()
                failure = {"published": False, "propagated": True}
            else:
                assert expect == "partial" and actual == [
                    line for line in oracle if json.loads(line)["id"].startswith("keep-")
                ]
                failure["published"] = True
        assert len(checkpoint_budgets) == 1
        failure["budgets_during_checkpoint"] = checkpoint_budgets[0]
        assert ctx.max_errored_blocks == global_budget and source.context.max_errored_blocks == error_budget
        present = set(checkpoint.iterdir())
        assert prior <= present
        new = present - prior
        failure["new_checkpoint_dirs"] = len(new)
        failure["new_checkpoint_bytes"] = sum(p.stat().st_size for d in new for p in d.rglob("*.parquet"))
        assert len(new) == (expect == "partial")

        def upstream_filter(batch):
            if any(text.as_py().startswith("drop") for text in batch["text"]):
                raise RuntimeError("Intentional error in caller transform")
            return batch

        upstream = source.map_batches(upstream_filter, batch_format="pyarrow")
        if error_budget != 0:
            half, caller = export(upstream, "caller")
            assert half == [line for line in oracle if json.loads(line)["id"].startswith("keep-")]
        else:
            try:
                export(upstream, "caller")
            except Exception as exc:
                if "Intentional error in caller transform" not in str(exc):
                    raise
                caller = {"propagated": True, "published": (work / "caller").exists()}
                assert not caller["published"]
            else:
                raise AssertionError("a strict upstream transform silently lost data")
        recovered, recovery = export(source, "recovery")
        assert recovered == oracle
        assert ctx.max_errored_blocks == global_budget and source.context.max_errored_blocks == error_budget
        result = {
            "ray": ray.__version__,
            "documents": documents,
            "input_rows": documents * 4,
            "error_budget": error_budget,
            "input_sha256": sources,
            "expected_sha256": checksum(oracle),
            "global_budget": global_budget,
            "healthy": normal,
            "uid_failure": failure,
            "upstream_skip": caller,
            "recovery": recovery,
        }
        (work / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(json.dumps(result), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=lambda p: Path(p).resolve())
    parser.add_argument("--expect", choices=("reject", "partial"), required=True)
    parser.add_argument("--documents", type=int, default=1024)
    parser.add_argument("--error-budget", type=int, default=-1)
    parser.add_argument("--global-budget", type=int)
    args = parser.parse_args()
    main(args.work, args.expect, args.documents, args.error_budget, args.global_budget)
