"""Time exact hash lookup on the batches emitted by the native suite scorer."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from benchmark_shared_suite_index import SUITES


def benchmark(args):
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))

    from data_juicer.ops.filter.benchmark_contamination_filter import (
        MIN_PARTITIONED_INDEX_HASHES,
        MIN_PARTITIONED_QUERY_HASHES,
        BenchmarkContaminationFilter,
    )
    from data_juicer.utils.constant import Fields

    scoring = BenchmarkContaminationFilter(
        benchmark_suites={name: str(args.prepared_run / f"reference-{i}.jsonl") for i, name in enumerate(SUITES)},
        index_cache_dir=str(args.index_cache),
        record_score_provenance=True,
    )
    lookup = scoring._lookup_hashes
    batches = []

    def capture(index, hashes, *, sorted_hashes=False):
        if sorted_hashes:
            batches.append((index, hashes))
        return lookup(index, hashes, sorted_hashes=sorted_hashes)

    paths = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(paths) != 4:
        raise ValueError("expected four input shards from the suite reservation replay")
    with patch.object(scoring, "_lookup_hashes", capture):
        for path in paths:
            rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
            for offset in range(0, len(rows), scoring.batch_size):
                texts = rows[offset : offset + scoring.batch_size]
                scoring.compute_stats_batched({"text": texts, Fields.stats: [{} for _ in texts]})
    partitioned = [
        hashes.size
        for index, hashes in batches
        if index.size >= MIN_PARTITIONED_INDEX_HASHES and hashes.size >= MIN_PARTITIONED_QUERY_HASHES
    ]
    if not partitioned:
        raise ValueError("scorer did not emit batches large enough for prefix lookup")

    expected = [lookup(index, hashes) for index, hashes in batches]
    seconds = {"full_search": [], "prefix_search": []}
    for repeat in range(args.repeats):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        for prefix in order:
            start = perf_counter()
            actual = [lookup(index, hashes, sorted_hashes=prefix) for index, hashes in batches]
            seconds["prefix_search" if prefix else "full_search"].append(perf_counter() - start)
            assert all(
                np.array_equal(actual_positions, expected_positions) and np.array_equal(actual_hits, expected_hits)
                for (actual_positions, actual_hits), (expected_positions, expected_hits) in zip(
                    actual, expected, strict=True
                )
            )
            del actual
    return {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "batches": len(batches),
        "query_hashes": sum(hashes.size for _, hashes in batches),
        "partitioned_batches": len(partitioned),
        "partitioned_query_hashes": sum(partitioned),
        "largest_index_hashes": max(index.size for index, _ in batches),
        "equal_positions_and_hits": True,
        "seconds": seconds,
        "median_seconds": {name: median(samples) for name, samples in seconds.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "prepared-run", "index-cache"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use a positive repeat count")
    print(json.dumps(benchmark(args), indent=2))
