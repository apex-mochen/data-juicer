"""Compare real MinHash banding with an exact Jaccard join on the same shingles."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from data_juicer.core.data import NestedDataset
from data_juicer.ops.common.helper_func import UnionFind
from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import HashKeys

FLOORS = (7, 8, 9, 10)
BAND_ROWS = (4, 8, 16)


def load_pairs(path, size):
    pairs = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            i, j, common, left, right = map(int, line.split())
            assert 0 <= i < size and 0 <= j < size and i != j
            key = min(i, j), max(i, j)
            assert key not in seen
            seen.add(key)
            union = left + right - common
            assert 0 <= common <= min(left, right) and 10 * common >= 7 * union
            pairs.append((i, j, common, union))
    return pairs


def signatures(path, work, workers):
    dataset = NestedDataset.from_parquet(str(path), cache_dir=str(work / "datasets-cache"))
    assert list(iter_column(dataset, "row_number")) == list(range(len(dataset)))
    op = DocumentMinhashDeduplicator(num_permutations=256, num_bands=32, num_rows_per_band=8, window_size=5)
    hashed = dataset.select_columns(["text"]).map(op.compute_hash, num_proc=workers)
    values = [b"".join(row) for row in iter_column(hashed, HashKeys.minhash)]
    assert len(values) == len(dataset) and {len(row) for row in values} == {256 * 8}
    return values


def band_components(values, width):
    tables = [dict() for _ in range(len(values[0]) // width)]
    union = UnionFind()
    candidate_count = 0
    for i, sig in enumerate(values):
        candidates = set()
        for band, table in enumerate(tables):
            key = sig[band * width : (band + 1) * width]
            bucket = table.setdefault(key, [])
            if bucket:
                union.union(bucket[0], i)
                candidates.update(bucket)
            bucket.append(i)
        candidate_count += len(candidates)
    return [union.find(i) for i in range(len(values))], candidate_count


def direct_match(values, width, i, j):
    left, right = values[i], values[j]
    return any(left[a : a + width] == right[a : a + width] for a in range(0, len(left), width))


def exact_oracle(pairs, size, floor):
    oracle = UnionFind()
    pair_count = 0
    for i, j, common, union in pairs:
        if 10 * common >= floor * union:
            oracle.union(i, j)
            pair_count += 1
    groups = len({oracle.find(i) for i in range(size)})
    return {"exact_pairs": pair_count, "oracle_components": groups}


def audit_layout(values, pairs, rows, selected_quality, selected_earliest):
    width = rows * 8
    roots, collision_candidates = band_components(values, width)
    verified = UnionFind()
    group_sizes = Counter(roots)
    retained = set(group_sizes)
    same_group_pairs = sum(size * (size - 1) // 2 for size in group_sizes.values())
    if rows == 8 and selected_quality is not None:
        assert retained == selected_earliest
        assert {roots[i] for i in selected_quality} == retained
        assert len(selected_quality) == len(retained)
    counters = {
        f"{floor / 10:.1f}": Counter({"exact_pairs": 0, "direct_collision": 0, "same_group": 0, "surviving_pairs": 0})
        for floor in FLOORS
    }
    for i, j, common, union in pairs:
        direct = direct_match(values, width, i, j)
        grouped = roots[i] == roots[j]
        assert not direct or grouped
        if direct:
            verified.union(i, j)
        for floor in FLOORS:
            if 10 * common < floor * union:
                break
            measures = counters[f"{floor / 10:.1f}"]
            measures["exact_pairs"] += 1
            measures["direct_collision"] += direct
            measures["same_group"] += grouped
            measures["surviving_pairs"] += i in retained and j in retained
            if rows == 8 and selected_quality is not None:
                measures["surviving_pairs_score_aware"] += i in selected_quality and j in selected_quality
    for measures in counters.values():
        measures["exact_pairs_separated"] = measures["exact_pairs"] - measures["same_group"]
        measures["pair_recall"] = measures["same_group"] / measures["exact_pairs"] if measures["exact_pairs"] else None
        measures["component_pair_precision"] = measures["same_group"] / same_group_pairs if same_group_pairs else None
    verified_roots = [verified.find(i) for i in range(len(values))]
    verified_sizes = Counter(verified_roots)
    verified_pairs = sum(n * (n - 1) // 2 for n in verified_sizes.values())
    same_verified = sum(verified_roots[i] == verified_roots[j] for i, j, _, _ in pairs)
    return {
        "bands": 256 // rows,
        "verified_collision_graph_at_0.7": {
            "components": len(verified_sizes),
            "same_component_pairs": verified_pairs,
            "exact_pairs_same_group": same_verified,
            "component_pair_precision": same_verified / verified_pairs if verified_pairs else None,
            "pair_recall": same_verified / len(pairs) if pairs else None,
            "max_component": max(verified_sizes.values()),
        },
        "unique_collision_candidates": collision_candidates,
        "rows_per_band": rows,
        "components": len(group_sizes),
        "max_component": max(group_sizes.values()),
        "same_component_pairs": same_group_pairs,
        "by_floor": counters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--score-aware", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True)
    import pyarrow.parquet as pq

    earliest = set(pq.read_table(args.baseline, columns=["row_number"])["row_number"].to_pylist())
    score_aware = set(pq.read_table(args.score_aware, columns=["row_number"])["row_number"].to_pylist())
    start = perf_counter()
    values = signatures(args.scored, args.work, args.workers)
    minhash_seconds = perf_counter() - start
    pairs = load_pairs(args.pairs, len(values))
    result = {
        "articles": len(values),
        "minhash_seconds": minhash_seconds,
        "oracle": {f"{floor / 10:.1f}": exact_oracle(pairs, len(values), floor) for floor in FLOORS},
        "layouts": {},
    }
    for rows in BAND_ROWS:
        receipt = audit_layout(values, pairs, rows, score_aware, earliest)
        result["layouts"][rows] = receipt
        print(json.dumps(receipt), flush=True)
    (args.work / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
