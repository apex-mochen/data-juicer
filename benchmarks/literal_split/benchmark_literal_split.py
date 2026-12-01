"""Measure fused word-count allocation and fused-filter export throughput."""

import argparse
import ast
import gc
import hashlib
import json
import platform
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
from datasets import disable_caching, disable_progress_bars
from data_juicer.core.data import NestedDataset
from data_juicer.core.exporter import Exporter
from data_juicer.ops.common import helper_func
from data_juicer.ops.filter.word_repetition_filter import WordRepetitionFilter
from data_juicer.ops.filter.words_num_filter import WordsNumFilter
from data_juicer.ops.op_fusion import FusedFilter
from data_juicer.utils.constant import Fields, StatsKeys


def splitter(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "split_on_whitespace"
    )
    namespace = vars(helper_func).copy()
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


def run_large(fused, document, function):
    sample = {"text": [document], Fields.stats: [{}]}
    gc.collect()
    with patch.object(helper_func, "split_on_whitespace", function):
        tracemalloc.start()
        try:
            result = fused.compute_stats_batched(sample)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return {"peak_mib": peak / 2**20, "words": result[Fields.stats][0][StatsKeys.num_words]}


def run_ordinary(fused, dataset, destination, function):
    gc.collect()
    with patch.object(helper_func, "split_on_whitespace", function):
        start = perf_counter()
        selected = fused.run(dataset)
        processed = perf_counter()
        Exporter.to_jsonl(selected, str(destination))
        completed = perf_counter()
    with destination.open("rb") as handle:
        signature = hashlib.file_digest(handle, "sha256").hexdigest()
    destination.unlink()
    return {
        "filter_seconds": processed - start,
        "through_export_seconds": completed - start,
        "sha256": signature,
        "retained_rows": len(selected),
    }


def main(args):
    disable_progress_bars()
    disable_caching()
    arms = {
        "upstream": splitter(args.upstream),
        "previous": splitter(args.previous),
        "revised": helper_func.split_on_whitespace,
    }
    execution = {"num_proc": 1, "auto_op_parallelism": False}
    large = FusedFilter("fused_word_count", [WordsNumFilter(**execution)])
    dataset = NestedDataset(pq.read_table(args.source, columns=["text"]).slice(0, 6000))
    ordinary = FusedFilter(
        "fused_word_filter",
        [WordsNumFilter(min_num=1, **execution), WordRepetitionFilter(max_ratio=1, **execution)],
    )
    ordinary.auto_op_parallelism = False
    if ordinary.runtime_np() != 1:
        raise ValueError("Expected a single worker for the CPU comparison")
    document = "a" * ((24 << 20) - 4) + "\nb\tc"
    report = {"python": platform.python_version(), "platform": platform.platform(), "large": {}, "ordinary": {}}
    for arm, function in arms.items():
        run_large(large, document, function)
        measurements = [run_large(large, document, function) for _ in range(3)]
        if any(row["words"] != 3 for row in measurements):
            raise ValueError(f"Incorrect word count for {arm}")
        report["large"][arm] = {
            "runs": measurements,
            "median_peak_mib": median(row["peak_mib"] for row in measurements),
        }
    baseline_digest = None
    raw = {name: [] for name in arms}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        output = Path(folder) / "retained.jsonl"
        names = tuple(arms)
        for repeat in range(6):
            offset = repeat % len(names)
            for arm in names[offset:] + names[:offset]:
                result = run_ordinary(ordinary, dataset, output, arms[arm])
                baseline_digest = baseline_digest or result["sha256"]
                if result["sha256"] != baseline_digest:
                    raise ValueError(f"Ordinary filter export changed for {arm}")
                if repeat:
                    raw[arm].append(result)
    for arm, values in raw.items():
        report["ordinary"][arm] = {
            "runs": values,
            "median_filter_seconds": median(row["filter_seconds"] for row in values),
            "median_through_export_seconds": median(row["through_export_seconds"] for row in values),
        }
    report["ordinary_rows"] = len(dataset)
    report["long_utf8_bytes"] = len(document)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: {a: {n: v for n, v in b.items() if n != "runs"} for a, b in report[k].items()}
                for k in ("large", "ordinary")
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "previous", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    main(parser.parse_args())
