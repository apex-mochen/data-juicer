"""Replay overlapping UID ranges with two lazy Ray MinHash results."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest
from benchmark_ray_bts_recipe import checksum, document_lines
from benchmark_ray_minhash_checkpoints import make_input


def worker(args):
    import ray

    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        RayBTSMinhashDeduplicator,
        RayBTSMinhashDeduplicatorWithUid,
    )

    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        operator = RayBTSMinhashDeduplicatorWithUid if args.mode == "provided" else RayBTSMinhashDeduplicator

        def make_operator():
            return operator(
                work_dir=str(args.output),
                tokenization="character",
                window_size=6,
                num_permutations=32,
                num_bands=8,
                num_rows_per_band=4,
                union_find_parallel_num=2,
            )

        first = make_operator()
        second = first if args.reuse else make_operator()
        results = [
            op.run(ray.data.read_parquet(path.as_posix(), override_num_blocks=8))
            for op, path in zip((first, second), args.worker)
        ]
        for index in (1, 0):
            results[index].write_parquet((args.output / f"retained-{index}").as_posix())
    finally:
        ray.shutdown()


def prepare_inputs(output, mode):
    prepared = []
    expected = []
    for index, count in enumerate((4096, 8192)):
        path = output / f"input-{index}.parquet"
        make_input(path, count)
        table = pq.read_table(path)
        originals = {row["id"]: row for row in table.to_pylist()}
        expected.append(sorted(document_lines(originals.values())))
        if index == 1:
            order = [row for replica in range(4) for row in range(replica, len(table), 4)]
            table = table.take(order)
        if mode == "provided":
            table = table.append_column("__dj__uid", pa.array(range(len(table)), type=pa.int64()))
        pq.write_table(table, path, row_group_size=1024)
        prepared.append(path)
    return prepared, expected


def run(args, checkout, path, inputs, expected, reuse):
    log = path / "recipe.log"
    for attempt in range(2):
        path.mkdir()
        command = [
            sys.executable,
            __file__,
            "--worker",
            *(str(p) for p in inputs),
            "--output",
            str(path),
            "--mode",
            args.mode,
        ]
        if reuse:
            command.append("--reuse")
        env = os.environ | {
            "PYTHONPATH": str(checkout),
            "RAY_TMPDIR": str(path),
            "RAY_DEDUP_LOGS": "0",
            "PYTHONUTF8": "1",
        }
        with log.open("wb") as stream:
            started = perf_counter()
            child = subprocess.run(command, cwd=checkout, env=env, stdout=stream, stderr=subprocess.STDOUT)
            seconds = perf_counter() - started
        if child.returncode == 0:
            break
        logs = log.read_text(encoding="utf-8", errors="replace")
        startup_error = "Failed to register worker to Raylet" in logs or "node timed out during startup" in logs
        if attempt or not startup_error or "MinHash time = " in logs:
            raise RuntimeError(f"Ray session exited with status {child.returncode}. See {log}.")
        path = path.with_name(path.name + "-retry")
        log = path / "recipe.log"

    exports = []
    for index, oracle in enumerate(expected):
        records = pq.read_table(path / f"retained-{index}").to_pylist()
        lines = sorted(document_lines(records))
        if lines != oracle:
            raise RuntimeError(f"Export {index} differs from its complete-record fixture. See {log}.")
        exports.append({"rows": len(lines), "sha256": checksum(lines)})
    return {"seconds": seconds, "exports": exports, "startup_retry": bool(attempt)}


def main(args):
    args.output.mkdir(parents=True)
    inputs, expected = prepare_inputs(args.output, args.mode)
    arms = {"fresh": args.before, "reused": args.after}
    report = {
        "mode": args.mode,
        "inputs": [digest(path)["sha256"] for path in inputs],
        "input_rows": [16384, 32768],
        "export_read_order": [1, 0],
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in arms.items()
        },
        "runs": {arm: [] for arm in arms},
    }
    for pair in range(args.pairs):
        for arm in arms if pair % 2 == 0 else reversed(arms):
            result = run(args, arms[arm], args.output / f"{pair}-{arm}", inputs, expected, reuse=arm == "reused")
            print(pair, arm, json.dumps(result), flush=True)
            report["runs"][arm].append(result)
    report["median_seconds"] = {arm: median(run["seconds"] for run in runs) for arm, runs in report["runs"].items()}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=name == "output")
    parser.add_argument("--mode", choices=("assigned", "provided"), required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--worker", type=Path, nargs=2)
    parser.add_argument("--reuse", action="store_true")
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        if options.before is None or options.after is None or options.pairs < 1:
            parser.error("provide --before and --after and a positive --pairs value")
        main(options)
