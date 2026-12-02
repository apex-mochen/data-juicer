"""Validate a verified MinHash export against a separate exact-pair reference."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from audit import direct_match, load_pairs, signatures
from data_juicer.ops.common.helper_func import UnionFind


def output_ids(path):
    return pq.read_table(path, columns=["row_number"])["row_number"].to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True)
    values = signatures(args.source, args.work, 8)
    pairs = load_pairs(args.pairs, len(values))
    ref = UnionFind()
    collision_edges = 0
    for i, j, _, _ in pairs:
        if direct_match(values, 8 * 8, i, j):
            collision_edges += 1
            ref.union(i, j)
    scores = (
        pq.read_table(args.source, columns=["__dj__stats__"])["__dj__stats__"]
        .combine_chunks()
        .field("word_rep_ratio")
        .to_pylist()
    )
    ranks = {}
    for row, score in enumerate(scores):
        root = ref.find(row)
        candidate = (score, row)
        ranks[root] = min(ranks.get(root, candidate), candidate)
    expected = sorted(row for _, row in ranks.values())
    actual = output_ids(args.run / "1-verified" / "output.parquet")
    assert actual == expected
    verified, unverified = set(actual), set(output_ids(args.run / "1-unverified" / "output.parquet"))
    receipt = {
        "verified_rows_match_exact_reference": True,
        "expected_retained": len(expected),
        "direct_collisions_with_jaccard_at_least_0.7": collision_edges,
        "remaining_pairs_at_least_0.7": {
            "verified": sum(i in verified and j in verified for i, j, _, _ in pairs),
            "unverified": sum(i in unverified and j in unverified for i, j, _, _ in pairs),
        },
        "remaining_pairs_at_least_0.8": {
            "verified": sum(i in verified and j in verified and 10 * c >= 8 * u for i, j, c, u in pairs),
            "unverified": sum(i in unverified and j in unverified and 10 * c >= 8 * u for i, j, c, u in pairs),
        },
        "selected_row_ids_sha256": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
    }
    (args.work / "reference.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
