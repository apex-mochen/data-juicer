"""Isolate Python score decoding from the complete CLI replay."""

import argparse
import json
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pyarrow.compute as pc

from data_juicer.core.data import NestedDataset
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
)
from data_juicer.utils.common_utils import iter_column

PATH = ("__dj__stats__", "word_rep_ratio")


def whole_struct(dataset):
    column, field = PATH
    return [row.get(field) if row is not None else None for row in iter_column(dataset, column)]


def projected_leaf(dataset):
    return list(DocumentMinhashDeduplicator._iter_representative_scores(dataset, PATH))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("wide", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True)
    arms = {"whole_struct": whole_struct, "projected_leaf": projected_leaf}
    receipt = {}
    for label, path in (("ordinary", args.ordinary), ("wide_stats", args.wide)):
        dataset = NestedDataset(NestedDataset.from_parquet(str(path), cache_dir=str(args.work / "datasets")))
        expected = whole_struct(dataset)
        with patch.object(pc, "struct_field", wraps=pc.struct_field) as project:
            assert projected_leaf(dataset) == expected
        assert project.call_count and all(call.args[1] == ["word_rep_ratio"] for call in project.call_args_list)
        runs = {name: [] for name in arms}
        for cycle in range(7):
            order = list(arms) if cycle % 2 == 0 else list(reversed(arms))
            for name in order:
                start = perf_counter()
                scores = arms[name](dataset)
                elapsed = perf_counter() - start
                assert scores == expected
                runs[name].append(elapsed)
        memory = {}
        for name, decode in arms.items():
            tracemalloc.start()
            try:
                scores = decode(dataset)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert scores == expected
            memory[name] = peak / (1 << 20)
        receipt[label] = {
            "rows": len(expected),
            "decode_seconds": runs,
            "median_seconds": {name: median(runs[name]) for name in arms},
            "peak_python_allocated_mib": memory,
        }
    (args.work / "decode.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
