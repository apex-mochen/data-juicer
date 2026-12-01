"""Inject an actor task retry after native MinHash has sent its bands."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines
from benchmark_ray_minhash_checkpoints import make_input


class InjectedHashFailure(RuntimeError):
    pass


def text_digest(text):
    return hashlib.sha256(json.dumps(text, ensure_ascii=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect", choices=("loss", "preserve"))
    parser.add_argument("--ray-nodes", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True)
    source_path = work / "input.parquet"
    make_input(source_path, 4096)
    table = pq.read_table(source_path)
    expected = {row["id"]: row for row in table.to_pylist()}
    target = text_digest(table["text"][:1024].to_pylist())
    sys.path.insert(0, str(Path.cwd()))
    import ray

    from data_juicer.core.executor.ray_executor import TempDirManager
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as module

    @ray.remote(num_cpus=0)
    class Attempts:
        def __init__(self):
            self.failed = None
            self.history = {}

        def record(self, task, texts, uids):
            self.history.setdefault((task, texts), []).append({"texts": texts, "uids": uids})
            if self.failed is None:
                self.failed = (task, texts)
                return True
            return False

        def failed_attempts(self):
            return self.history[self.failed]

    cluster = None
    try:
        if args.ray_nodes == 1:
            ray.init(
                address="local",
                num_cpus=8,
                num_gpus=0,
                object_store_memory=256 << 20,
                include_dashboard=False,
                logging_level="ERROR",
            )
        else:
            from ray.cluster_utils import Cluster

            cluster = Cluster()
            for _ in range(args.ray_nodes):
                cluster.add_node(num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
            ray.init(address=cluster.address, logging_level="ERROR")
            cluster.wait_for_nodes()
        live_nodes = sum(node["Alive"] for node in ray.nodes())
        assert live_nodes == args.ray_nodes, live_nodes

        ray.data.DataContext.get_current().actor_task_retry_on_errors = [InjectedHashFailure]
        attempts = Attempts.remote()
        original = module.MinhashCalculator

        class InjectAfterBands(original):
            def calc_minhash(self, text_list, uids, thread_num=4):
                super().calc_minhash(text_list, uids, thread_num=thread_num)
                if isinstance(uids, int):
                    uids = range(uids, uids + len(text_list))
                digest = text_digest(text_list.to_pylist())
                task = ray.get_runtime_context().get_task_id()
                if digest == target and ray.get(attempts.record.remote(task, digest, list(uids))):
                    raise InjectedHashFailure("Injected retry after C++ MinHash submitted bands")

        module.MinhashCalculator = InjectAfterBands
        op = module.RayBTSMinhashCppDeduplicator(
            work_dir=str(work),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        source = ray.data.from_arrow(table)
        out = work / "retained"
        map_batches = ray.data.Dataset.map_batches

        def control_hash_batch_size(dataset, fn, *args, **kwargs):
            if fn is InjectAfterBands:
                kwargs.update(batch_size=1024, max_task_retries=1)
            return map_batches(dataset, fn, *args, **kwargs)

        with (
            TempDirManager(str(work / ".tmp" / ray.get_runtime_context().get_job_id())),
            patch.object(ray.data.Dataset, "map_batches", control_hash_batch_size),
        ):
            op.run(source).write_parquet(out.as_posix())
        runs = ray.get(attempts.failed_attempts.remote())
        assert len(runs) == 2 and runs[0]["texts"] == runs[1]["texts"], "Failed task did not replay the same texts"
        rows = pq.read_table(out).to_pylist()
        oracle = sorted(document_lines(expected.values()))
        lines = sorted(document_lines(rows))
        report = {
            "input_rows": len(table),
            "input_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "live_ray_nodes": live_nodes,
            "expected_rows": len(expected),
            "expected_multiset_sha256": checksum(oracle),
            "retained_rows": len(rows),
            "retained_multiset_sha256": checksum(lines),
            "missing": len(expected.keys() - {row["id"] for row in rows}),
            "matches_oracle": lines == oracle,
            "attempted_batch_rows": [len(run["uids"]) for run in runs],
            "uid_first_last": [[run["uids"][0], run["uids"][-1]] for run in runs],
            "text_batch_sha256": runs[0]["texts"],
            "same_text_batch": True,
            "same_uids_on_retry": runs[0]["uids"] == runs[1]["uids"],
            "checkpoints_cleaned": not list((work / ".tmp").glob("**/*.parquet")),
        }
        (work / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        if args.expect == "preserve":
            assert report["same_uids_on_retry"] and report["matches_oracle"]
        elif args.expect == "loss":
            assert not report["same_uids_on_retry"] and not report["matches_oracle"]
    finally:
        ray.shutdown()
        if cluster is not None:
            cluster.shutdown()


if __name__ == "__main__":
    main()
