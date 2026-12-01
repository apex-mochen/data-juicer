"""Check all public-corpus recipe exports against baseline native band components."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq


def native_components(texts, bands, committed_uids):
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    parent = list(range(len(texts)))

    def find(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    first_uid_by_band = {}
    runtime = Mock()
    runtime.get_runtime_context.return_value.get_node_id.return_value = "reference"
    with patch.object(native, "ray", runtime):
        settings = (bands * 4, bands, 4, 2, "text", "character", 6)
        if committed_uids:
            actor = Mock()
            calculator = native.MinhashCalculator({"reference": [actor]}, *settings)
        else:
            actor = runtime.get_actor.return_value
            calculator = native.MinhashCalculator(1, *settings)
        for offset in range(0, len(texts), native.BATCH_SIZE):
            batch = texts.slice(offset, native.BATCH_SIZE)
            uid_input = list(range(offset, offset + len(batch))) if committed_uids else offset
            calculator.calc_minhash(batch, uid_input)
            (pairs,) = actor.set_hash_pairs.remote.call_args.args
            for shard, band_key, uid in pairs:
                first_uid = first_uid_by_band.setdefault((shard, band_key), uid)
                root = find(uid)
                first_root = find(first_uid)
                parent[max(root, first_root)] = min(root, first_root)
    return [find(uid) for uid in range(len(texts))]


def check_layout(root, layout, result, committed_uids):
    from data_juicer.ops.common.special_characters import VARIOUS_WHITESPACES

    work = root / layout
    table = pq.read_table(work / "input.parquet", columns=["id", "text"])
    unique = {}
    for source_id, text in zip(table["id"].to_pylist(), table["text"].to_pylist()):
        current_text = unique.setdefault(source_id, text)
        if text != current_text:
            raise ValueError(f"Input has distinct texts for the same source ID in {layout}")

    components = native_components(pa.array(list(unique.values())), result["bands"], committed_uids)
    # The recipe normalizes whitespace after selecting the retained records.
    translation = str.maketrans({char: " " for char in VARIOUS_WHITESPACES})
    expected_texts = {source_id: text.strip().translate(translation) for source_id, text in unique.items()}
    source_components = dict(zip(unique, components))
    component_count = len(set(components))
    reports = {}
    representatives = {"before": defaultdict(set), "after": defaultdict(set)}
    for path in sorted(work.glob("*/retained.parquet")):
        output = pq.read_table(path, columns=["id", "text"])
        output_ids = output["id"].to_pylist()
        mismatched_texts = sum(
            source_id in expected_texts and expected_texts[source_id] != text
            for source_id, text in zip(output_ids, output["text"].to_pylist(), strict=True)
        )
        known_ids = [source_id for source_id in output_ids if source_id in source_components]
        observed = Counter(source_components[source_id] for source_id in known_ids)
        arm = path.parent.name.rsplit("-", 1)[1]
        for source_id in known_ids:
            representatives[arm][source_components[source_id]].add(source_id)
        report = {
            "rows": len(output_ids),
            "unknown_source_ids": len(output_ids) - len(known_ids),
            "mismatched_texts": mismatched_texts,
            "missing_components": component_count - len(observed),
            "extra_rows_within_components": sum(count - 1 for count in observed.values()),
        }
        reports[path.parent.name] = report
    expected_runs = result["pairs_per_layout"] * 2
    if len(reports) != expected_runs:
        raise ValueError(f"Found {len(reports)} exports in {layout}, expected {expected_runs}")
    return {
        "distinct_exact_texts": len(unique),
        "reference_components": component_count,
        "components_with_multiple_representatives": {
            arm: sum(len(ids) > 1 for ids in values.values()) for arm, values in representatives.items()
        },
        "exports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Path to benchmark.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--committed-uids", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    result = json.loads(args.benchmark.read_text(encoding="utf-8"))
    report = {
        layout: check_layout(args.benchmark.parent, layout, result, args.committed_uids) for layout in result["layouts"]
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    failed = False
    for layout, summary in report.items():
        invalid = [
            name
            for name, run in summary["exports"].items()
            if any(
                run[key]
                for key in (
                    "unknown_source_ids",
                    "mismatched_texts",
                    "missing_components",
                    "extra_rows_within_components",
                )
            )
        ]
        print(layout, summary["reference_components"], "components", len(invalid), "invalid exports")
        if invalid:
            failed = True
            print("Invalid exports:", ", ".join(invalid))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
