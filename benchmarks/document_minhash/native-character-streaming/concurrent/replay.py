"""Measure native MinHash memory with a mixture of short and long documents."""

import argparse
import hashlib
import json
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import ray

from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as operator

FINEWEB_SHA = "22a10c07caf6c3873bb96f5fb60e241789bbd8e4d218fa3a738543ef4f3cf928"
DOCS = 512
LONG_CHARS = 65536
OUTLIER_CHARS = 524288
NEAR_DUPLICATE = (76, 394)


def prepare(source, work, workload):
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == FINEWEB_SHA
    table = pq.read_table(source, columns=["text", "id"])
    corpus = "\n".join(table["text"].to_pylist())
    offset = 0
    original = []
    for i, row in enumerate(table.slice(0, DOCS).to_pylist()):
        text = row["text"]
        source_id = row["id"]
        if i % 4 == 0:
            length = OUTLIER_CHARS if workload == "outliers" and i % 64 == 0 else LONG_CHARS
            text = corpus[offset : offset + length]
            assert len(text) == length
            source_id = f"fineweb-corpus:{offset}"
            offset += length
        original.append({"row_id": i, "id": source_id, "text": text, "group": i % 4})
    assert len(original) == DOCS and len({row["text"] for row in original}) == DOCS
    (work / "inputs").mkdir()
    # The fixture has one distinct-text band collision. Place its two records
    # together, in representative order, so worker scheduling cannot change the winner.
    winner, replaced = (48, 394) if workload == "outliers" else NEAR_DUPLICATE
    companion = winner + 1
    layout = original[:]
    layout[companion], layout[replaced] = layout[replaced], layout[companion]
    for start in range(0, DOCS, 64):
        pairs = [row for row in layout[start : start + 64] for _ in range(2)]
        pq.write_table(pa.Table.from_pylist(pairs), work / "inputs" / f"fineweb-{start:04}.parquet")
    return original


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def sample_process_tree():
    driver = psutil.Process()
    stop = Event()
    stats = {"peak_tree_rss_bytes": 0, "rss_samples": 0}

    def sample():
        while not stop.is_set():
            total = 0
            for process in [driver, *driver.children(recursive=True)]:
                try:
                    total += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            stats["peak_tree_rss_bytes"] = max(stats["peak_tree_rss_bytes"], total)
            stats["rss_samples"] += 1
            stop.wait(0.025)

    thread = Thread(target=sample)
    thread.start()
    try:
        yield stats
    finally:
        stop.set()
        thread.join()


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
                    "start": started,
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
                "override_num_blocks": 8,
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
    with sample_process_tree() as memory:
        session = perf_counter()
        ray.init(address="local", num_cpus=8, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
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
    assert len(ids) == len(original) - 1 and len(set(ids)) == len(ids)
    assert set(range(len(original))) - set(ids) == {NEAR_DUPLICATE[1]}
    for row in actual:
        assert all(row[k] == v for k, v in original[row["row_id"]].items())
    return {
        "input_rows": 2 * len(original),
        "retained": len(actual),
        "dropped_distinct_ids": sorted(set(range(len(original))) - set(ids)),
        "rows_sha256": digest(sorted(actual, key=lambda row: row["row_id"])),
        "ordered_sha256": digest(actual),
        "recipe_seconds": elapsed,
        "session_seconds": session_seconds,
        **memory,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("workload", choices=("ordinary", "outliers"))
    args = p.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    rows = prepare(args.source, work, args.workload)
    run = full(work, rows)
    report = {
        **run,
        "source_sha256": FINEWEB_SHA,
        "long_documents": DOCS // 4,
        "streaming_eligible_documents": sum(len(row["text"]) >= 131072 for row in rows),
        "text_characters": sum(len(row["text"]) for row in rows),
        "ray": ray.__version__,
        "pyarrow": pa.__version__,
    }
    (work / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(report))


if __name__ == "__main__":
    main()
