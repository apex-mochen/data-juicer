"""Check the distinct source records for native MinHash band collisions."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as module


def check(prepared):
    inputs = {}
    for source in sorted(prepared.glob("*.parquet")):
        for row in pq.read_table(source).to_pylist():
            inputs[row["row_id"]] = row
    rows = sorted(inputs)
    assert rows == list(range(512))
    runtime = Mock()
    runtime.get_runtime_context.return_value.get_node_id.return_value = "validate"
    assigned = {"validate": Mock()}
    aggregator = {"validate": [Mock()]}
    with patch.object(module, "ray", runtime):
        calculator = module.MinhashCalculator(assigned, aggregator, 64, 8, 8, 2, "text", "character", 13, False)

    signature = hashlib.sha256()
    owner = {}
    collisions = set()
    for start in range(0, len(rows), 32):
        texts = pa.array([inputs[row]["text"] for row in rows[start : start + 32]])
        with patch.object(module, "ray", runtime):
            calculator.calc_minhash(texts, start)
        pairs = aggregator["validate"][0].set_hash_pairs.remote.call_args.args[0]
        for shard, key, uid in sorted(pairs):
            signature.update(f"{shard}:{key.hex()}:{uid}\n".encode())
        for partition, key, row in pairs:
            first = owner.setdefault((partition, key), row)
            if first != row:
                collisions.add(tuple(sorted((first, row))))
    return {"colliding_distinct_ids": sorted(collisions), "signature_sha256": signature.hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.prepared)))
