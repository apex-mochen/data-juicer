"""Measure native Ray MinHash memory on shared FineWeb inputs and long-text fixtures."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock, patch

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import ray

from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as operator

FINEWEB_SHA = "22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928"
SIZES = {"varied": 524288, "repeated": 524288}
DOCS = 32


def prepare(source, work, workload):
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == FINEWEB_SHA
    batch = next(pq.ParquetFile(source).iter_batches(batch_size=DOCS, columns=["text", "id"]))
    original = []
    target = SIZES[workload]
    corpus = None
    if workload == "varied":
        texts = pq.read_table(source, columns=["text"])["text"].to_pylist()
        corpus = "\n".join(texts)
        assert len(corpus) >= target * (DOCS // 4)
    for i, row in enumerate(batch.to_pylist()):
        text = row["text"]
        source_id = row["id"]
        if i % 4 == 0 and corpus is not None:
            offset = target * (i // 4)
            text = corpus[offset : offset + target]
            source_id = f"fineweb-corpus:{offset}"
        elif i % 4 == 0:
            text = ((text + "\n") * (1 + target // (len(text) + 1)))[:target]
        original.append({"row_id": i, "id": source_id, "text": text, "group": i % 4})
    assert len(original) == DOCS and len({row["text"] for row in original}) == DOCS
    (work / "inputs").mkdir()
    for index in range(2):
        pq.write_table(pa.Table.from_pylist(original), work / "inputs" / f"fineweb-{index}.parquet")
    return original


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def isolated(rows):
    inputs = pa.array([r["text"] for r in rows])
    runtime = Mock()
    runtime.get_runtime_context.return_value.get_node_id.return_value = "worker"
    aggregator = Mock()
    process = psutil.Process()
    with patch.object(operator, "ray", runtime):
        calculator = operator.MinhashCalculator(
            {"worker": Mock()},
            {"worker": [aggregator]},
            64,
            8,
            8,
            2,
            "text",
            "character",
            13,
            False,
        )
        pre_hash_peak = process.memory_info().peak_wset
        start = perf_counter()
        calculator.calc_minhash(inputs, 1 << 62)
        seconds = perf_counter() - start
        memory = process.memory_info()
    aggregator.set_hash_pairs.remote.assert_called_once()
    (pairs,) = aggregator.set_hash_pairs.remote.call_args.args
    bands = sorted((partition, key.hex(), uid) for partition, key, uid in pairs)
    return {
        "input_documents": len(rows),
        "bands": len(bands),
        "sha256": digest(bands),
        "pre_hash_peak_worker_bytes": pre_hash_peak,
        "peak_worker_bytes": memory.peak_wset,
        "seconds": seconds,
    }


class ProfiledCalculator(operator.MinhashCalculator):
    def __call__(self, table):
        started = perf_counter()
        result = super().__call__(table)
        elapsed = perf_counter() - started
        process = psutil.Process()
        print(
            "MINHASH_ACTOR_METRIC",
            json.dumps(
                {
                    "pid": process.pid,
                    "rows": len(table),
                    "peak_worker_bytes": process.memory_info().peak_wset,
                    "seconds": elapsed,
                }
            ),
            flush=True,
        )
        return result


def full(work, original):
    out = work / "output.parquet"
    recipe = work / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "project_name": "native-minhash-shingle-batching",
                "dataset": {"configs": [{"type": "local", "path": (work / "inputs").as_posix()}]},
                "export_path": out.as_posix(),
                "export_type": "parquet",
                "executor_type": "ray",
                "ray_address": "auto",
                "work_dir": (work / "op").as_posix(),
                "job_id": work.name,
                "override_num_blocks": 2,
                "open_tracer": False,
                "auto_op_parallelism": False,
                "process": [
                    {
                        "ray_bts_minhash_cpp_deduplicator": {
                            "tokenization": "character",
                            "window_size": 13,
                            "lowercase": False,
                            "num_permutations": 64,
                            "num_bands": 8,
                            "num_rows_per_band": 8,
                            "union_find_parallel_num": 2,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    session = perf_counter()
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        start = perf_counter()
        with patch.object(operator, "MinhashCalculator", ProfiledCalculator):
            runpy.run_path(sys.argv[0], run_name="__main__")
        elapsed = perf_counter() - start
    finally:
        ray.shutdown()
    session_seconds = perf_counter() - session
    files = [out] if out.is_file() else sorted(out.rglob("*.parquet"))
    actual = [row for f in files for row in pq.read_table(f).to_pylist()]
    ids = [row["row_id"] for row in actual]
    assert ids and len(ids) == len(set(ids))
    for row in actual:
        assert all(row[k] == v for k, v in original[row["row_id"]].items())
    return {
        "input_rows": 2 * len(original),
        "retained": len(actual),
        "rows_sha256": digest(sorted(actual, key=lambda row: row["row_id"])),
        "ordered_sha256": digest(actual),
        "recipe_seconds": elapsed,
        "session_seconds": session_seconds,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("mode", choices=("isolated", "full"))
    p.add_argument("workload", choices=SIZES)
    p.add_argument("--fixture", type=Path, help="Read already assembled Parquet for the isolated hash")
    args = p.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    if args.mode == "isolated":
        if args.fixture is None:
            p.error("--fixture is required for isolated hashing")
        rows = pq.read_table(args.fixture).to_pylist()
        assert len(rows) == DOCS and len({row["text"] for row in rows}) == DOCS
    else:
        rows = prepare(args.source, work, args.workload)
    run = isolated(rows) if args.mode == "isolated" else full(work, rows)
    report = {
        **run,
        "source_sha256": FINEWEB_SHA,
        "workload": args.workload,
        "text_characters": sum(len(row["text"]) for row in rows),
        "ray": ray.__version__,
        "pyarrow": pa.__version__,
    }
    (work / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(report))


if __name__ == "__main__":
    main()
