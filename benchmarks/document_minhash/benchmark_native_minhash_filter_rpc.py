"""Measure real Ray RPCs in the native MinHash filter on dense and sparse UIDs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import ray


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as module
    from data_juicer.utils.constant import HashKeys

    ray.init(
        address="local",
        num_cpus=6,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    report = {"rows": 8192, "partitions": 4, "scenarios": {}}
    try:
        actor_class = module.define_bts_union_find()
        actors = [actor_class.options(name=f"union_find_{i}").remote(256, 4, i, 20, 10, [], 0, []) for i in range(4)]
        filter_rows = module.MinhashFilter(1, 4, 20, 10)
        for label, buckets, per_bucket in (("dense", 4, 2048), ("sparse", 256, 32)):
            uids = [bucket * module.BATCH_SIZE + slot for bucket in range(buckets) for slot in range(per_bucket)]
            duplicate_by_actor = [[] for _ in actors]
            for uid in uids:
                if uid % 2:
                    duplicate_by_actor[uid // module.BATCH_SIZE % len(actors)].append(uid)
            ray.get(
                [actor.union_list.remote([0, *duplicates]) for actor, duplicates in zip(actors, duplicate_by_actor)]
            )
            ray.get([actor.squeeze.remote() for actor in actors])
            rows = pa.table({HashKeys.uid: uids, "record": list(range(len(uids)))})
            expected = [pos for pos, uid in enumerate(uids) if uid % 2 == 0]
            original_get_actor = ray.get_actor
            # A separate warm call counts actor resolutions. The timed calls use the ordinary Ray API.
            with patch.object(module.ray, "get_actor", wraps=original_get_actor) as resolve:
                result = filter_rows(rows)
                assert result["record"].to_pylist() == expected
                lookups = resolve.call_count
            samples = []
            for _ in range(5):
                started = perf_counter()
                result = filter_rows(rows)
                samples.append(perf_counter() - started)
                assert result["record"].to_pylist() == expected

            report["scenarios"][label] = {
                "uid_buckets": buckets,
                "rows_per_bucket": per_bucket,
                "actor_resolutions_per_call": lookups,
                "retained_rows": len(expected),
                "retained_order_sha256": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                "seconds": samples,
                "median_seconds": median(samples),
            }
    finally:
        ray.shutdown()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
