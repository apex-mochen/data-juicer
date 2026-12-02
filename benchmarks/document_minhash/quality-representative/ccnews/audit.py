"""Audit which documents each MinHash representative replaces on CC-News."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import pyarrow as pa
import pyarrow.parquet as pq
from prepare import shingles, tokenize

from data_juicer.core.data import NestedDataset
from data_juicer.ops.common.helper_func import UnionFind
from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import HashKeys


def cluster(dataset, workers):
    op = DocumentMinhashDeduplicator(num_permutations=256, num_bands=32, num_rows_per_band=8, window_size=5)
    hashed = dataset.select_columns(["text"]).map(op.compute_hash, num_proc=workers)
    indices = [dict() for _ in range(op.num_bands)]
    union_find = UnionFind()
    for row, signature in enumerate(iter_column(hashed, HashKeys.minhash)):
        for key, band in zip(signature, indices):
            first = band.setdefault(key, row)
            if first != row:
                union_find.union(first, row)
    groups = defaultdict(list)
    for row in range(len(hashed)):
        groups[union_find.find(row)].append(row)
    return groups


def summarize_group(rows, ids):
    first = ids[0]
    best = max(ids, key=lambda i: (rows[i]["score"], -i))
    documents = {i: shingles(tokenize(rows[i]["text"])) for i in ids}

    def similarities(winner):
        a = documents[winner]
        return {i: len(a & b) / len(a | b) for i, b in documents.items() if i != winner}

    before, after = similarities(first), similarities(best)
    return {
        "earliest": first,
        "quality": best,
        "size": len(ids),
        "replacement_score_gain": rows[best]["score"] - rows[first]["score"],
        "hosts_differ": rows[first]["domain"] != rows[best]["domain"],
        "urls_differ": rows[first]["url"] != rows[best]["url"],
        "exact_texts": len({rows[i]["text"] for i in ids}),
        "jaccard_by_suppressed_row": {
            "earliest": before,
            "quality": after,
        },
    }


def quantiles(values):
    values = sorted(values)
    n = len(values) - 1
    return {"min": values[0], "p10": values[round(0.1 * n)], "median": median(values), "max": values[-1]}


def summary(groups):
    changed = [group for group in groups if group["earliest"] != group["quality"]]
    pairs = {}
    thresholds = (0.5, 0.7, 0.8)
    for choice in ("earliest", "quality"):
        all_scores = [score for group in groups for score in group["jaccard_by_suppressed_row"][choice].values()]
        changed_scores = [score for group in changed for score in group["jaccard_by_suppressed_row"][choice].values()]
        pairs[choice] = {
            "all_pairs": len(all_scores),
            "jaccard_quantiles": quantiles(all_scores),
            "pairs_below_threshold": {t: sum(s < t for s in all_scores) for t in thresholds},
            "changed_group_pairs_below_threshold": {t: sum(s < t for s in changed_scores) for t in thresholds},
        }
    replacement_floors = {}
    for floor in (0.0, 0.5, 0.7, 0.8, 0.9):
        accepted = [
            group for group in changed if group["jaccard_by_suppressed_row"]["quality"][group["earliest"]] >= floor
        ]
        replacement_floors[floor] = {
            "representative_changes": len(accepted),
            "retained_score_gain": sum(g["replacement_score_gain"] for g in accepted),
        }
    return {
        "representative_swap_jaccard_floors": replacement_floors,
        "multirow_groups": len(groups),
        "histogram_of_group_sizes": dict(sorted(Counter(item["size"] for item in groups).items())),
        "all_exact_text_groups": sum(group["exact_texts"] == 1 for group in groups),
        "changed_groups": len(changed),
        "changed_to_other_host": sum(group["hosts_differ"] for group in changed),
        "changed_to_other_url": sum(group["urls_differ"] for group in changed),
        "mean_score_gain_in_changed_groups": mean(group["replacement_score_gain"] for group in changed),
        "suppressed_row_pairs": pairs,
    }


def export_split(root, groups, inspected, rows):
    # Keep all members of a MinHash component on the same side of the split.
    root.mkdir()
    keys = sorted(groups)
    random.Random(822).shuffle(keys)
    holdout = set(keys[: len(keys) // 10])
    quality_by_root = {group["earliest"]: group["quality"] for group in inspected}
    selections = {"baseline": [], "quality": [], "holdout": []}
    for first in sorted(groups):
        doc = {"id": str(first), "text": rows[first]["text"]}
        if first in holdout:
            selections["holdout"].append(doc)
        else:
            selections["baseline"].append(doc)
            best = quality_by_root.get(first, first)
            selections["quality"].append({"id": doc["id"], "text": rows[best]["text"]})
    for name, selection in selections.items():
        pq.write_table(pa.Table.from_pylist(selection), root / f"{name}.parquet")
    return {
        "training_groups": len(selections["baseline"]),
        "holdout_groups": len(holdout),
        "seed": 822,
        "training_representative_changes": sum(
            group["earliest"] != group["quality"] and group["earliest"] not in holdout for group in inspected
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    data = args.work / "input.parquet"
    dataset = NestedDataset.from_parquet(str(data), cache_dir=str(args.output.parent / "audit-cache"))
    groups = cluster(dataset, args.workers)
    rows = pq.read_table(data, columns=["text", "domain", "url", "score"]).to_pylist()
    inspected = [summarize_group(rows, ids) for ids in groups.values() if len(ids) > 1]
    kept = json.loads((args.work / "results.json").read_text(encoding="utf-8"))["selected_row_numbers"]
    one_member_groups = [ids[0] for ids in groups.values() if len(ids) == 1]
    assert sorted(one_member_groups + [g["earliest"] for g in inspected]) == kept["baseline"]
    assert sorted(one_member_groups + [g["quality"] for g in inspected]) == kept["quality"]
    assert set(kept["quality"]) == set(kept["presort"])
    receipt = summary(inspected)
    receipt["input_parquet_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    receipt["shingle_tokenization"] = "Unicode letters and digits, casefolded, 5-word sets on both texts"
    receipt["workers"] = args.workers
    receipt["train_eval_split"] = export_split(args.output.parent / "model-split", groups, inspected, rows)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
