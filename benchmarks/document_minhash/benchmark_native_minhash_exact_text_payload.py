"""Measure the native calculator's serialized hash-aggregator submission."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    report = {}
    for label, groups, copies in (("repeated", 512, 8), ("unique", 4096, 1)):
        texts = [hashlib.shake_256(str(i).encode("ascii")).hexdigest(32) for i in range(groups) for _ in range(copies)]
        runtime = Mock()
        runtime.get_runtime_context.return_value.get_node_id.return_value = "payload-probe"
        with patch.object(native, "ray", runtime):
            calculator = native.MinhashCalculator(
                num_hash_aggregators_per_node=1,
                num_permutation=256,
                num_bands=64,
                num_rows_per_band=4,
                union_find_parallel_num=2,
                text_key="text",
                tokenization="character",
                window_size=6,
            )
            calculator.calc_minhash(pa.array(texts), uid_begin=0)
        submission = runtime.get_actor.return_value.set_hash_pairs.remote.call_args.args
        report[label] = {
            "rows": len(texts),
            "unique_texts": groups,
            "band_pairs": len(submission[0]),
            "duplicate_uid_links": len(submission[1]) if len(submission) == 2 else 0,
            "pickle_payload_bytes": len(pickle.dumps(submission, protocol=5)),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
