"""Replay exact-similarity guards on scored CC-News and fixed MinHash components."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset
from data_juicer.ops.common.helper_func import UnionFind
from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import HashKeys

STATS = "__dj__stats__"
METRIC = "word_rep_ratio"
POLICIES = (
    ("earliest", None),
    ("score", None),
    ("anchor", 0.7),
    ("coverage", 0.7),
    ("anchor", 0.8),
    ("coverage", 0.8),
)


def minhash_components(scored, work, workers):
    dataset = NestedDataset.from_parquet(str(scored), cache_dir=str(work / "datasets-cache"))
    op = DocumentMinhashDeduplicator(num_permutations=256, num_bands=32, num_rows_per_band=8, window_size=5)
    hashed = dataset.select_columns(["text"]).map(op.compute_hash, num_proc=workers)
    tables = [dict() for _ in op.hash_ranges]
    graph = UnionFind()
    for i, signature in enumerate(iter_column(hashed, HashKeys.minhash)):
        for band, key in zip(tables, signature):
            first = band.setdefault(key, i)
            if first != i:
                graph.union(first, i)
    components = defaultdict(list)
    for i in range(len(dataset)):
        components[graph.find(i)].append(i)
    return components


def grams(text):
    terms = re.findall(r"[^\W_]+", text.casefold())
    return set(zip(terms, terms[1:], terms[2:], terms[3:], terms[4:]))


def jaccard(left, right):
    overlap = len(left & right)
    union = len(left) + len(right) - overlap
    return overlap / union if union else 1.0


def pick(components, scores, texts, mode, threshold):
    selected = []
    checks = 0
    for nodes in components.values():
        anchor = nodes[0]
        if mode == "earliest":
            selected.append(anchor)
            continue
        if mode == "score":
            selected.append(min(nodes, key=lambda i: (scores[i], i)))
            continue

        candidates = sorted(
            (i for i in nodes if scores[i] < scores[anchor]),
            key=lambda i: (scores[i], i),
        )
        winner = anchor
        if candidates:
            signatures = {anchor: grams(texts[anchor])}
            required = [anchor]
            if mode == "coverage":
                for i in nodes[1:]:
                    signatures[i] = grams(texts[i])
                    checks += 1
                    if jaccard(signatures[anchor], signatures[i]) >= threshold:
                        required.append(i)
            for candidate in candidates:
                if candidate not in signatures:
                    signatures[candidate] = grams(texts[candidate])
                for member in required:
                    if member == candidate:
                        continue
                    checks += 1
                    if jaccard(signatures[candidate], signatures[member]) < threshold:
                        break
                else:
                    winner = candidate
                    break
        selected.append(winner)
    return sorted(selected), checks


def compare_coverage(components, texts, selections, thresholds):
    selected = {policy: set(rows) for policy, rows in selections.items()}
    counters = {
        policy: {str(floor): {"below_floor": 0, "new_below_floor_vs_earliest": 0} for floor in thresholds}
        for policy in selections
    }
    for nodes in components.values():
        if len(nodes) == 1:
            continue
        signatures = {i: grams(texts[i]) for i in nodes}
        anchor = nodes[0]
        anchor_sims = {i: jaccard(signatures[anchor], node) for i, node in signatures.items()}
        by_winner = {}
        for policy, chosen in selected.items():
            (winner,) = chosen.intersection(nodes)
            if winner not in by_winner:
                by_winner[winner] = {i: jaccard(signatures[winner], g) for i, g in signatures.items()}
            sims = by_winner[winner]
            for floor in thresholds:
                metrics = counters[policy][str(floor)]
                metrics["below_floor"] += sum(score < floor for i, score in sims.items() if i != winner)
                metrics["new_below_floor_vs_earliest"] += sum(
                    score < floor <= anchor_sims[i] for i, score in sims.items() if i != winner
                )
    return counters


def identity(path):
    table = pq.read_table(path, columns=["row_number", STATS])
    return dict(
        zip(
            table["row_number"].to_pylist(),
            table[STATS].combine_chunks().field(METRIC).to_pylist(),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("earliest_reference", type=Path)
    parser.add_argument("score_reference", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    args.work.mkdir(parents=True)

    start = perf_counter()
    table = pq.read_table(args.scored)
    assert table["row_number"].to_pylist() == list(range(len(table)))
    texts = table["text"].to_pylist()
    scores = table[STATS].combine_chunks().field(METRIC).to_pylist()
    assert all(0 <= score <= 1 for score in scores)
    components = minhash_components(args.scored, args.work, args.workers)
    prep_seconds = perf_counter() - start
    print("Read and cluster seconds", prep_seconds, flush=True)

    selections, measurements = {}, defaultdict(list)
    for cycle in range(args.cycles):
        mixed = POLICIES[cycle:] + POLICIES[:cycle]
        for mode, floor in mixed:
            policy = mode if floor is None else f"{mode}-{floor}"
            path = args.work / f"{cycle+1}-{policy}.parquet"
            start = perf_counter()
            selected, checks = pick(components, scores, texts, mode, floor)
            rank_seconds = perf_counter() - start
            pq.write_table(table.take(selected), path)
            export_seconds = perf_counter() - start
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if policy in selections:
                assert selected == selections[policy]
            selections[policy] = selected
            result = {
                "rank_seconds": rank_seconds,
                "rank_export_seconds": export_seconds,
                "checks": checks,
                "parquet_sha256": digest,
            }
            measurements[policy].append(result)
            print(cycle + 1, policy, json.dumps(result), flush=True)

    for trials in measurements.values():
        assert len({trial["parquet_sha256"] for trial in trials}) == 1
    for policy, ref in (("earliest", args.earliest_reference), ("score", args.score_reference)):
        ids = selections[policy]
        assert {i: scores[i] for i in ids} == identity(ref)
    counts = compare_coverage(components, texts, selections, (0.5, 0.7, 0.8, 0.9))
    for floor in (0.7, 0.8):
        assert counts[f"coverage-{floor}"][str(floor)]["new_below_floor_vs_earliest"] == 0

    initial = set(selections["earliest"])
    result = {
        "input_rows": len(table),
        "components": len(components),
        "nontrivial_components": sum(len(x) > 1 for x in components.values()),
        "shared_read_and_minhash_seconds": prep_seconds,
        "policies": {
            policy: {
                "retained": len(ids),
                "changed": len(ids) - len(initial.intersection(ids)),
                "mean_word_repetition": mean(scores[i] for i in ids),
                "similarity": counts[policy],
                "rank_export_seconds_median": median(r["rank_export_seconds"] for r in measurements[policy]),
                "rank_seconds_median": median(r["rank_seconds"] for r in measurements[policy]),
                "samples": measurements[policy],
            }
            for policy, ids in selections.items()
        },
    }
    (args.work / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({name: {k: v for k, v in row.items() if k != "samples"} for name, row in result["policies"].items()})
    )


if __name__ == "__main__":
    main()
