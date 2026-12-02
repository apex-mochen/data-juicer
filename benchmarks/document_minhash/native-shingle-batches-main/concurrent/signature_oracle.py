"""Check the distinct source records for native MinHash band collisions."""

import argparse
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow.parquet as pq

from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as module
from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c
from data_juicer.ops.deduplicator.tokenize import n_grams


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

    owner = {}
    collisions = set()
    for start in range(0, len(rows), 32):
        tokens = [n_grams(calculator.tokenization_func(inputs[row]["text"]), 13) for row in rows[start : start + 32]]
        pairs = calc_minhash_batch_c(
            tokens,
            start,
            calculator.perm_a,
            calculator.perm_b,
            calculator.empty_hash_value,
            calculator.hash_ranges,
            calculator.union_find_parallel_num,
            4,
        )
        for partition, key, row in pairs:
            first = owner.setdefault((partition, key), row)
            if first != row:
                collisions.add(tuple(sorted((first, row))))
    return sorted(collisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    args = p.parse_args()
    print(json.dumps({"colliding_distinct_ids": check(args.prepared)}))
