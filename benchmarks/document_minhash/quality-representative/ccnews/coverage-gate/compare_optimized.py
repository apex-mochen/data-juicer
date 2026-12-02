"""Compare exact coverage guards with and without text deduplication and a length bound."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
from replay import METRIC, STATS, grams, minhash_components, pick


def exact_at_least(left, right, floor, counters):
    counters["predicates"] += 1
    largest = max(len(left), len(right))
    if largest and min(len(left), len(right)) / largest < floor:
        counters["length_rejections"] += 1
        return False
    counters["intersections"] += 1
    overlap = len(left & right)
    union = len(left) + len(right) - overlap
    return (overlap / union if union else 1.0) >= floor


def optimized_pick(components, scores, texts, floor):
    counters = {"predicates": 0, "length_rejections": 0, "intersections": 0}
    selected = []
    for nodes in components.values():
        anchor = nodes[0]
        candidates = sorted((i for i in nodes if scores[i] < scores[anchor]), key=lambda i: (scores[i], i))
        winner = anchor
        if candidates:
            anchor_text = texts[anchor]
            # Equality is exact. Candidates retain their own ID and score even when their text matches.
            signatures = {text: grams(text) for text in dict.fromkeys(texts[i] for i in nodes)}
            root = signatures[anchor_text]
            required = [
                text
                for text, signature in signatures.items()
                if text == anchor_text or exact_at_least(root, signature, floor, counters)
            ]
            tried = set()
            for candidate in candidates:
                text = texts[candidate]
                if text in tried:
                    continue
                tried.add(text)
                candidate_signature = signatures[text]
                if all(
                    text == member or exact_at_least(candidate_signature, signatures[member], floor, counters)
                    for member in required
                ):
                    winner = candidate
                    break
        selected.append(winner)
    return sorted(selected), counters


def stress_components(table, components, scores, texts, copies):
    # Amplify only real mixed-text components with an alternative lower-score representative.
    eligible = {
        key
        for key, group in components.items()
        if any(scores[i] < scores[group[0]] for i in group[1:]) and len({texts[i] for i in group}) > 1
    }
    by_row = {i: root for root, nodes in components.items() for i in nodes}
    indices = []
    result = {root: [] for root in components}
    for i in range(len(table)):
        root = by_row[i]
        count = copies if root in eligible else 1
        result[root].extend(range(len(indices), len(indices) + count))
        indices.extend([i] * count)
    return table.take(indices), result, len(eligible)


def run_pairs(table, components, work, floor, pairs):
    work.mkdir()
    scores = table[STATS].combine_chunks().field(METRIC).to_pylist()
    texts = table["text"].to_pylist()
    outputs = {}
    receipts = {"reference": [], "optimized": []}
    for pair in range(1, pairs + 1):
        arms = ("reference", "optimized") if pair % 2 else ("optimized", "reference")
        for arm in arms:
            start = perf_counter()
            if arm == "reference":
                ids, checks = pick(components, scores, texts, "coverage", floor)
                counters = {"predicates": checks, "length_rejections": 0, "intersections": checks}
            else:
                ids, counters = optimized_pick(components, scores, texts, floor)
            rank = perf_counter() - start
            path = work / f"{pair}-{arm}.parquet"
            pq.write_table(table.take(ids), path)
            export = perf_counter() - start
            if arm in outputs:
                assert ids == outputs[arm]
            outputs[arm] = ids
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            receipts[arm].append({**counters, "rank_seconds": rank, "rank_export_seconds": export, "sha256": digest})
        assert outputs["reference"] == outputs["optimized"]
    all_hashes = {trial["sha256"] for arm in receipts.values() for trial in arm}
    (digest,) = all_hashes
    return {
        "input_rows": len(table),
        "components": len(components),
        "rows_retained": len(outputs["optimized"]),
        "floor": floor,
        "output_sha256": digest,
        "arms": {
            arm: {
                "median_rank_seconds": median(run["rank_seconds"] for run in runs),
                "median_rank_export_seconds": median(run["rank_export_seconds"] for run in runs),
                "predicates": runs[0]["predicates"],
                "set_intersections": runs[0]["intersections"],
                "length_rejections": runs[0]["length_rejections"],
                "runs": runs,
            }
            for arm, runs in receipts.items()
        },
    }


def verify_small_cases():
    texts = [
        "one two three four five six seven eight nine ten",
        "one two three four five six seven eight nine ten",
        "one two three four five six seven eight nine eleven",
        "tiny text",
        "two terms",
        "tiny text",
        "one two three four five six seven eight nine eleven",
    ]
    # Identical text with a different score must preserve the original winner's row index.
    scores = [0.7, 0.2, 0.1, 0.7, 0.2, 0.1, 0.1]
    groups = {0: [0, 1, 2, 6], 3: [3, 4, 5]}
    for floor in (0.0, 0.5, 0.7, 0.8, 1.0):
        expected, _ = pick(groups, scores, texts, "coverage", floor)
        actual, _ = optimized_pick(groups, scores, texts, floor)
        assert actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--stress-copies", type=int, default=8)
    cfg = parser.parse_args()

    verify_small_cases()
    cfg.work.mkdir(parents=True)
    start = perf_counter()
    table = pq.read_table(cfg.scored)
    assert table["row_number"].to_pylist() == list(range(len(table)))
    components = minhash_components(cfg.scored, cfg.work, cfg.workers)
    grouping_seconds = perf_counter() - start
    scores = table[STATS].combine_chunks().field(METRIC).to_pylist()
    texts = table["text"].to_pylist()
    stress, grouped_stress, amplified = stress_components(table, components, scores, texts, cfg.stress_copies)
    result = {
        "shared_read_and_minhash_seconds": grouping_seconds,
        "stress_copies_per_member": cfg.stress_copies,
        "amplified_components": amplified,
        "comparisons": {},
    }
    for floor in (0.7, 0.8):
        for name, data, groups in (("natural", table, components), ("stress", stress, grouped_stress)):
            key = f"{name}-{floor}"
            receipt = run_pairs(data, groups, cfg.work / key, floor, cfg.pairs)
            result["comparisons"][key] = receipt
            print(key, receipt["input_rows"], receipt["output_sha256"], flush=True)
    (cfg.work / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
