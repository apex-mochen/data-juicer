"""Measure native Ray MinHash memory on shared FineWeb inputs and long-text fixtures."""

import argparse
import hashlib
import json
import os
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
SIZES = {"short": 0, "medium": 16384, "long": 65536, "repeated": 65536}
DOCS = 128


def prepare(source, work, workload):
    shards = sorted(source.glob("*.parquet"))
    assert len(shards) == 2
    assert all(path.is_file() for path in shards)
    originals = pq.read_table(shards[0]).to_pylist()
    assert originals == pq.read_table(shards[1]).to_pylist()
    assert len(originals) == DOCS
    assert all(len(row["text"]) == 65536 for row in originals)
    (work / "inputs").mkdir()
    from shutil import copyfile

    for path in shards:
        copyfile(path, work / "inputs" / path.name)
    return originals


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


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
            TOKENIZER,
            5,
            False,
            tokenizer_model=TOKENIZER_MODEL,
        )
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
                "dataset": {
                    "configs": [{"type": "local", "path": (work / "inputs").as_posix()}]
                },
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
                            "tokenization": TOKENIZER,
                            "tokenizer_model": TOKENIZER_MODEL,
                            "window_size": 5,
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
    scratch = (
        Path(os.environ["DJ_BENCH_RAY_TEMP"])
        / hashlib.blake2s(str(work).encode(), digest_size=6).hexdigest()
    )
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        _temp_dir=str(scratch),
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
    p.add_argument(
        "--tokenizer", choices=("space", "punctuation", "sentencepiece"), required=True
    )
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.tokenizer == "sentencepiece" and args.model is None:
        p.error("SentencePiece requires --model")
    global TOKENIZER, TOKENIZER_MODEL
    TOKENIZER_MODEL = str(args.model.resolve()) if args.model else None
    TOKENIZER = args.tokenizer
    work = args.work.resolve()
    work.mkdir(parents=True)
    rows = prepare(args.source, work, args.workload)
    run = isolated(rows) if args.mode == "isolated" else full(work, rows)
    report = {
        **run,
        "source_sha256": FINEWEB_SHA,
        "workload": args.workload,
        "tokenizer": args.tokenizer,
        "text_characters": sum(len(row["text"]) for row in rows),
        "ray": ray.__version__,
        "pyarrow": pa.__version__,
    }
    (work / "result.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("RESULT", json.dumps(report))


if __name__ == "__main__":
    main()
