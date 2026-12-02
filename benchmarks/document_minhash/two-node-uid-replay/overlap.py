"""Check overlapping native and Python Ray MinHash invocations in one work directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster

from replay import build, native, python, sha


@ray.remote(num_cpus=0)
class Gate:
    def __init__(self):
        self.started = False
        self.released = False

    def hold_first_batch(self):
        if self.started:
            return False
        self.started = True
        return True

    def status(self):
        return self.started, self.released

    def release(self):
        self.released = True


def pause(gate):
    if ray.get(gate.hold_first_batch.remote()):
        deadline = monotonic() + 45
        while not ray.get(gate.status.remote())[1]:
            if monotonic() >= deadline:
                raise TimeoutError("the sibling job did not finish in time")
            sleep(0.05)


def run(root, healthy_op, source, expected):
    ctx = ray.data.DataContext.get_current()
    ctx.max_errored_blocks = 0
    ctx.execution_options.preserve_order = True
    gate = Gate.remote()
    map_batches = ray.data.Dataset.map_batches
    good_input = ray.data.read_parquet(source.as_posix(), override_num_blocks=16)
    bad_input = ray.data.from_arrow(
        [
            pa.table({"id": ["reject-1", "reject-2"], "text": ["intentional bad batch"] * 2}),
            pa.table({"id": ["write-1", "write-2"], "text": ["healthy sibling batch"] * 2}),
        ]
    )
    bad_input.context.max_errored_blocks = -1
    shared = root / "shared"
    uid_root = shared / ".tmp" / ray.get_runtime_context().get_job_id()

    class WaitingNative(native.MinhashCalculator):
        def calc_minhash(self, text_list, uids, thread_num=4):
            super().calc_minhash(text_list, uids, thread_num)
            pause(gate)

    class WaitingPython(python.RayBTSMinhashDeduplicator):
        def calc_minhash(self, text_list, uids):
            super().calc_minhash(text_list, uids)
            pause(gate)

    def fail_one_uid_batch(dataset, callback, *args, **kwargs):
        if getattr(callback, "__name__", None) == "assign_uid":

            def assign_then_fail(table):
                result = callback(table)
                identity = table["id"][0].as_py()
                if isinstance(identity, str) and identity.startswith("reject"):
                    raise ValueError("intentional sibling UID write failure")
                return result

            return map_batches(dataset, assign_then_fail, *args, **kwargs)
        return map_batches(dataset, callback, *args, **kwargs)

    options = dict(
        work_dir=str(shared),
        tokenization="character",
        window_size=10,
        num_permutations=32,
        num_rows_per_band=4,
        num_bands=8,
        union_find_parallel_num=2,
    )
    good_cls = native.RayBTSMinhashCppDeduplicator if healthy_op == "native" else WaitingPython
    bad_cls = python.RayBTSMinhashDeduplicator if healthy_op == "native" else native.RayBTSMinhashCppDeduplicator

    def consume_good():
        result = good_cls(**options).run(good_input)
        result.write_parquet((root / "healthy-output").as_posix())
        return sorted(pq.read_table(root / "healthy-output").to_pylist(), key=lambda row: row["id"])

    def attempt_bad():
        result = bad_cls(**options).run(bad_input)
        result.write_parquet((root / "bad-output").as_posix())
        raise AssertionError("an incomplete sibling job wrote output")

    # Enforce the order with a gate inside hashing instead of relying on wall time.
    selected_calculator = WaitingNative if healthy_op == "native" else native.MinhashCalculator
    try:
        with (
            patch.object(native, "MinhashCalculator", selected_calculator),
            patch.object(ray.data.Dataset, "map_batches", fail_one_uid_batch),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            healthy = pool.submit(consume_good)
            try:
                deadline = monotonic() + 35
                while not ray.get(gate.status.remote())[0]:
                    if healthy.done():
                        raise RuntimeError("the good job ended before the overlap window") from healthy.exception()
                    if monotonic() >= deadline:
                        raise TimeoutError("healthy hashing never reached the gate")
                    sleep(0.05)
                before = set(uid_root.iterdir())
                assert len(before) == 1 and next(iter(before)).is_dir()
                try:
                    pool.submit(attempt_bad).result(timeout=30)
                except Exception as exc:
                    if "intentional sibling UID write failure" not in str(exc):
                        raise
                assert not healthy.done()
                after = set(uid_root.iterdir())
                assert before == after
                assert not (root / "bad-output").exists()
            finally:
                ray.get(gate.release.remote())
            actual = healthy.result(timeout=45)

        assert actual == expected
        assert bad_input.context.max_errored_blocks == -1 and ctx.max_errored_blocks == 0
        result = {
            "healthy_impl": healthy_op,
            "input_rows": 4096,
            "retained_rows": len(actual),
            "records_sha256": sha(actual),
            "sibling_failure_propagated": True,
            "overlap_confirmed_by_gate": True,
            "healthy_checkpoints_before": len(before),
            "healthy_checkpoints_after": len(after),
            "failed_checkpoints_after": len(after - before),
        }
        (root / "overlap.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        ray.kill(gate)


def main(root, healthy):
    root.mkdir()
    source, expected = build(root)
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=6, include_dashboard=False, object_store_memory=256 << 20)
        cluster.add_node(num_cpus=6, object_store_memory=256 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        assert sum(1 for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU")) == 2
        run(root, healthy, source, expected)
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("healthy", choices=("native", "python"))
    args = p.parse_args()
    main(args.root.resolve(), args.healthy)
