"""Run both automatic UID Ray MinHash operators on two logical Ray nodes."""

import argparse
import hashlib
import json
from itertools import cycle
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.cluster_utils import Cluster
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native
from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as python


class RetryAfterBands(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(root, tag_occurrences=False):
    original = [
        {
            "id": i,
            "text": hashlib.shake_256(f"text-{i}".encode()).hexdigest(48),
            "payload": hashlib.shake_256(f"payload-{i}".encode()).hexdigest(64),
        }
        for i in range(1024)
    ]
    source = root / "input"
    source.mkdir()
    for wave in range(4):
        for batch in range(4):
            records = original[batch * 256 : (batch + 1) * 256]
            if tag_occurrences:
                records = [{**row, "text": f"{row['text']}|{wave}"} for row in records]
            pq.write_table(pa.Table.from_pylist(records), source / f"{wave:02}-{batch:02}.parquet")
    return source, original


@ray.remote(num_cpus=0)
class Ledger:
    def __init__(self):
        self.attempts = {}
        self.injected = {}
        self.failed_tasks = set()
        self.all_nodes = set()
        self.all_actors = set()
        self.uid_nodes = set()
        self.uid_prefixes = set()

    def record(self, task, node, actor, texts, uids):
        self.all_nodes.add(node)
        if actor:
            self.all_actors.add(actor)
        for text, uid in zip(texts, uids, strict=True):
            self.attempts.setdefault(text, []).append((uid, node))
            self.uid_prefixes.add(uid // (1 << 62))
        target = min(uids) // (1 << 62) if actor else node
        if (
            target not in self.injected
            and task not in self.failed_tasks
            and all(len(self.attempts[text]) == 1 for text in texts)
        ):
            self.injected[target] = list(texts)
            self.failed_tasks.add(task)
            return True
        return False

    def note_assignment(self, node):
        self.uid_nodes.add(node)

    def report(self):
        failed = []
        for texts in self.injected.values():
            observations = [self.attempts[text] for text in texts]
            first_uids = [row[0][0] for row in observations]
            failed.append(
                {
                    "min_observations_per_row": min(map(len, observations)),
                    "max_observations_per_row": max(map(len, observations)),
                    "same_UIDs": all(len(row) >= 2 and len({uid for uid, _ in row}) == 1 for row in observations),
                    "failed_batch_rows": len(texts),
                    "rows_retried_on_other_node": sum(len({node for _, node in row}) > 1 for row in observations),
                    "uid_range": [min(first_uids), max(first_uids)],
                }
            )
        return {
            "hash_nodes": len(self.all_nodes),
            "assignment_nodes": len(self.uid_nodes),
            "observed_uid_prefixes": sorted(self.uid_prefixes),
            "hash_actors": len(self.all_actors),
            "retry_batches": len(failed),
            "same_UIDs": all(item["same_UIDs"] for item in failed),
            "retried_rows": sum(item["failed_batch_rows"] for item in failed),
            "retried_on_other_node": sum(item["rows_retried_on_other_node"] > 0 for item in failed),
            "rows_retried_on_other_node": sum(item["rows_retried_on_other_node"] for item in failed),
            "retry_details": failed,
        }


def run(root, op_name, expected, source):
    ledger = Ledger.remote()
    ctx = ray.data.DataContext.get_current()
    ctx.max_errored_blocks = 0
    ctx.actor_task_retry_on_errors = [RetryAfterBands]
    ctx.execution_options.preserve_order = True
    args = {
        "work_dir": str(root),
        "window_size": 10,
        "ignore_pattern": r"\|[0-3]$",
        "tokenization": "character",
        "num_permutations": 32,
        "num_bands": 8,
        "num_rows_per_band": 4,
        "union_find_parallel_num": 2,
    }

    def fail_once(text, uids):
        worker = ray.get_runtime_context()
        actor = worker.get_actor_id() if op_name == "native" else None
        triggered = ray.get(ledger.record.remote(worker.get_task_id(), worker.get_node_id(), actor, text, uids))
        if triggered:
            raise RetryAfterBands("intentional test retry after MinHash band submission")

    class RetryingNative(native.MinhashCalculator):
        def calc_minhash(self, text_list, uids, thread_num=4):
            super().calc_minhash(text_list, uids, thread_num)
            fail_once(text_list.to_pylist(), uids)

    class RetryingPython(python.RayBTSMinhashDeduplicator):
        def _get_map_batches_kwargs(self):
            return super()._get_map_batches_kwargs() | {"max_retries": 1, "retry_exceptions": True}

        def calc_minhash(self, text_list, uid_list):
            super().calc_minhash(text_list, uid_list)
            fail_once(text_list.to_pylist(), uid_list)

    notes = sorted(node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU"))
    locations = cycle(notes)
    actual_map_batches = ray.data.Dataset.map_batches

    def pin_uid_tasks(dataset, function, *args, **kwargs):
        if getattr(function, "__name__", None) == "assign_uid":

            def traced_assignment(table):
                result = function(table)
                ray.get(ledger.note_assignment.remote(ray.get_runtime_context().get_node_id()))
                return result

            def placement():
                return {"scheduling_strategy": NodeAffinitySchedulingStrategy(next(locations), soft=False)}

            kwargs["ray_remote_args_fn"] = placement
            return actual_map_batches(dataset, traced_assignment, *args, **kwargs)
        return actual_map_batches(dataset, function, *args, **kwargs)

    try:
        dataset = ray.data.read_parquet(source.as_posix(), override_num_blocks=16)
        start = perf_counter()
        with (
            patch.object(native, "MinhashCalculator", RetryingNative),
            patch.object(ray.data.Dataset, "map_batches", pin_uid_tasks),
        ):
            cls = native.RayBTSMinhashCppDeduplicator if op_name == "native" else RetryingPython
            op = cls(**args)
            result = op.run(dataset)
            out = root / f"{op_name}-output"
            result.write_parquet(out.as_posix())
        time = perf_counter() - start
        actual = pq.read_table(out).to_pylist()
        canonical = []
        for record in actual:
            text, wave = record["text"].rsplit("|", 1)
            assert wave in ("0", "1", "2", "3")
            canonical.append({**record, "text": text})
        actual_sorted = sorted(canonical, key=lambda item: item["id"])
        recorded = ray.get(ledger.report.remote())
        recorded.update(
            {
                "retained": len(actual),
                "matched": actual_sorted == expected,
                "records_sha256": sha(actual_sorted),
                "seconds": time,
            }
        )
        (root / f"{op_name}.json").write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
        print(op_name, json.dumps(recorded), flush=True)
        assert actual_sorted == expected, recorded
        assert recorded["hash_nodes"] == recorded["assignment_nodes"] == 2, recorded
        assert recorded["retry_batches"] == 2 and recorded["same_UIDs"], recorded
        assert recorded["observed_uid_prefixes"] == ([0, 1] if op_name == "native" else [0]), recorded
    finally:
        ray.kill(ledger)


def main(root, operator):
    root.mkdir()
    source, expected = build(root, tag_occurrences=True)
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=6, include_dashboard=False, object_store_memory=256 << 20)
        cluster.add_node(num_cpus=6, object_store_memory=256 << 20)
        ray.init(address=cluster.address, log_to_driver=False)
        assert sum(1 for n in ray.nodes() if n["Alive"] and n["Resources"].get("CPU")) == 2
        run(root, operator, expected, source)
    finally:
        ray.shutdown()
        cluster.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("operator", choices=("native", "python"))
    a = p.parse_args()
    main(a.root.resolve(), a.operator)
