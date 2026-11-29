"""Measure the operator's n-gram digest generation on the mixed audit corpus."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import psutil
import pyarrow.parquet as pq


def benchmark(args):
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))
    from data_juicer.ops.filter.benchmark_contamination_filter import (
        BenchmarkContaminationFilter,
    )

    paths = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(paths) != 4:
        raise ValueError("expected the four query shards from the suite reservation benchmark")
    texts = [text for path in paths for text in pq.read_table(path, columns=["text"])["text"].to_pylist()]
    operator = BenchmarkContaminationFilter(tokenization="char", ngram_size=13)
    if args.join_documents:
        texts = [" ".join(texts)]
    inputs = [operator._normalize(text) for text in texts]
    del texts

    seconds = []
    checksums = []
    for _ in range(args.repeats):
        digest = hashlib.sha256()
        start = perf_counter()
        for text in inputs:
            digest.update(operator._ngram_hashes(text).astype("<u8", copy=False))
        seconds.append(perf_counter() - start)
        checksums.append(digest.hexdigest())
    assert len(set(checksums)) == 1
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "documents": len(inputs),
        "ngrams": sum(max(0, len(text) - 12) for text in inputs),
        "digest_sha256": checksums[0],
        "seconds": seconds,
        "median_seconds": median(seconds),
        "peak_working_set_mib": peak / 2**20 if peak is not None else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--prepared-run", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--join-documents", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use a positive repeat count")
    print(json.dumps(benchmark(args), indent=2))
