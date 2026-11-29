"""Measure Arrow worker caches for one wide shard with disk caching enabled."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from benchmark_shared_suite_index import SUITES
from datasets import enable_caching, load_dataset


def probe(args):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip()
    sys.path.insert(0, str(args.checkout))
    from data_juicer.ops.filter.benchmark_contamination_filter import (
        BenchmarkContaminationFilter,
    )
    from data_juicer.utils.constant import Fields

    args.reader_cache.mkdir(parents=True)
    enable_caching()
    data = load_dataset("parquet", data_files=str(args.input), split="train", cache_dir=str(args.reader_cache))
    suites = {name: str(args.prepared_run / f"reference-{i}.jsonl") for i, name in enumerate(SUITES)}
    op = BenchmarkContaminationFilter(
        benchmark_suites=suites,
        skip_op_error=True,
        num_proc=2,
        auto_op_parallelism=False,
        record_score_provenance=True,
        index_cache_dir=str(args.warm_cache),
    )
    scored = op.run(data, reduce=False)
    assert len(scored) == len(data) and scored.column_names == [*data.column_names, Fields.stats]
    caches = sorted(args.reader_cache.rglob("cache-*.arrow"))
    assert len(caches) == 2
    versions = [(path.stat().st_mtime_ns, path.stat().st_size) for path in caches]
    scores = scored.data.column(Fields.stats)
    replay = op.run(data, reduce=False)
    assert replay.data.column(Fields.stats).equals(scores)
    assert sorted(args.reader_cache.rglob("cache-*.arrow")) == caches
    assert [(path.stat().st_mtime_ns, path.stat().st_size) for path in caches] == versions
    return {
        "revision": revision,
        "rows": len(scored),
        "cache_reused_on_replay": True,
        "score_sha256": hashlib.sha256(json.dumps(scores.to_pylist(), sort_keys=True).encode()).hexdigest(),
        "worker_cache_file_bytes": [size for _, size in versions],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "input", "prepared-run", "warm-cache", "reader-cache"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    print(json.dumps(probe(parser.parse_args()), indent=2))
