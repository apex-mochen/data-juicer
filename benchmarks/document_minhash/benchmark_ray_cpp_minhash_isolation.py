"""Run the public Ray recipe with native C++ MinHash, alone and chained."""

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest
from benchmark_ray_bts_recipe import checksum, document_lines
from benchmark_ray_minhash_checkpoints import make_input


def worker(recipe_path, cpus, shuffle_checkpoint_rows=False):
    import ray

    from data_juicer.ops.deduplicator import minhash, tokenize

    print(f"Native extensions: {minhash.__file__}, {tokenize.__file__}", flush=True)
    ray.init(
        address="local",
        num_cpus=cpus,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        if shuffle_checkpoint_rows:
            read_parquet = ray.data.read_parquet

            def shuffle_rows(table):
                indices = np.random.default_rng(42).permutation(len(table))
                return table.take(pa.array(indices))

            def read_with_permuted_checkpoint(paths, *args, **kwargs):
                dataset = read_parquet(paths, *args, **kwargs)
                if isinstance(paths, (str, Path)) and ".tmp" in Path(paths).parts:
                    return dataset.map_batches(shuffle_rows, batch_format="pyarrow")
                return dataset

            ray.data.read_parquet = read_with_permuted_checkpoint

        sys.argv = ["tools/process_data.py", "--config", str(recipe_path)]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        ray.shutdown()


def run_recipe(args, checkout, work, source, expected, chained, allow_wrong_rows=False):
    work.mkdir()
    output = work / "retained.parquet"
    recipe = work / "recipe.yaml"
    minhash_op = {
        "ray_bts_minhash_cpp_deduplicator": {
            "tokenization": "character",
            "window_size": 6,
            "num_permutations": args.bands * 4,
            "num_bands": args.bands,
            "num_rows_per_band": 4,
            "union_find_parallel_num": 2,
        }
    }
    normalize = {"whitespace_normalization_mapper": {}}
    process = [minhash_op, normalize, minhash_op] if chained else [minhash_op, normalize]
    config = {
        "project_name": "cpp-minhash-run-isolation",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": output.as_posix(),
        "export_type": "parquet",
        "executor_type": "ray",
        "ray_address": "auto",
        "work_dir": (work / "work").as_posix(),
        "job_id": work.name,
        "override_num_blocks": 12,
        "open_tracer": False,
        "auto_op_parallelism": False,
        "process": process,
    }
    recipe.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "RAY_TMPDIR": str(work),
        "RAY_DEDUP_LOGS": "0",
        "PYTHONUTF8": "1",
    }
    command = [
        sys.executable,
        __file__,
        "--worker",
        str(recipe),
        "--cpus",
        str(args.cpus),
    ]
    if args.shuffle_checkpoint_rows:
        command.append("--shuffle-checkpoint-rows")
    log_path = work / "recipe.log"
    with log_path.open("wb") as log:
        start = perf_counter()
        result = subprocess.run(
            command,
            cwd=checkout,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
        seconds = perf_counter() - start
    messages = log_path.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        collision = re.search(r"The name id_generators_\w+ .* already taken", messages)
        if chained and collision:
            return {"status": "actor_name_collision", "seconds_to_failure": seconds}
        raise RuntimeError(f"Recipe failed with exit {result.returncode}. See {log_path}.")

    rows = pq.read_table(output).to_pylist()
    lines = sorted(document_lines(rows))
    if not allow_wrong_rows:
        assert lines == expected, f"Full-record mismatch in {work}"
    assert not list((work / "work").glob("**/.tmp/**/*.parquet")), f"Checkpoint left in {work}"
    hash_times = [float(value) for value in re.findall(r"MinHash time = ([\d.]+)", messages)]
    assert len(hash_times) == (2 if chained else 1), hash_times
    return {
        "status": "ok",
        "seconds": seconds,
        "minhash_stage_seconds": hash_times,
        "retained_rows": len(rows),
        "retained_multiset_sha256": checksum(lines),
        "matches_full_record_oracle": lines == expected,
        "missing_full_records": len(set(expected) - set(lines)),
        "extra_duplicate_rows": len(lines) - len(set(lines)),
        "checkpoint_files_after_export": 0,
    }


def make_recipe_input(path, documents, attachment_bytes, copies=4, hot_copies=0):
    oracle = make_input(path, documents)
    if not attachment_bytes and copies == 4 and not hot_copies:
        return oracle

    table = pq.read_table(path)
    if copies != 4 or hot_copies:
        repeats = np.full(documents, copies, dtype=np.int64)
        repeats[0] += hot_copies
        table = table.take(pa.array(np.repeat(np.arange(0, len(table), 4), repeats)))
    if attachment_bytes:
        attachments = [
            hashlib.shake_256(f"attachment-{row}".encode("ascii")).hexdigest(attachment_bytes // 2)
            for row in range(documents)
        ]
        table = table.append_column("attachment", pa.array([attachments[row] for row in table["id"].to_pylist()]))
        rows = [json.loads(line) for line in oracle]
        for row in rows:
            row["attachment"] = attachments[row["id"]]
        oracle = sorted(document_lines(rows))
    pq.write_table(table, path, row_group_size=1024)
    return oracle


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    expected = make_recipe_input(source, args.documents, args.attachment_bytes, args.copies, args.hot_copies)
    arms = {"before": args.before, "after": args.after}
    report = {
        "cpus": args.cpus,
        "attachment_bytes": args.attachment_bytes,
        "shuffle_checkpoint_rows": args.shuffle_checkpoint_rows,
        "input_rows": args.documents * args.copies + args.hot_copies,
        "copies_per_group": args.copies,
        "extra_copies_of_first_group": args.hot_copies,
        "bands": args.bands,
        "input_sha256": digest(source)["sha256"],
        "expected_rows": len(expected),
        "expected_multiset_sha256": checksum(expected),
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in arms.items()
        },
        "standalone": {"before": [], "after": []},
        "chained": {"before": [], "after": []},
    }
    modes = []
    if not args.chained_only:
        modes.append(("standalone", False))
    if not args.standalone_only:
        modes.append(("chained", True))
    for mode, chained in modes:
        for pair in range(args.pairs):
            for arm in arms if pair % 2 == 0 else reversed(arms):
                work = args.output / f"{mode}-{pair}-{arm}"
                result = run_recipe(
                    args,
                    arms[arm],
                    work,
                    source,
                    expected,
                    chained,
                    allow_wrong_rows=args.shuffle_checkpoint_rows and arm == "before",
                )
                if result["status"] != "ok" and arm == "after":
                    raise RuntimeError(f"Candidate hit an actor name collision. See {work}.")
                print(mode, pair, arm, json.dumps(result), flush=True)
                report[mode][arm].append(result)
    if report["standalone"]["after"]:
        report["standalone_median_seconds"] = {
            arm: median(run["seconds"] for run in report["standalone"][arm]) for arm in arms
        }
    if report["chained"]["after"]:
        report["chained_median_candidate_seconds"] = median(run["seconds"] for run in report["chained"]["after"])
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "worker"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    parser.add_argument("--documents", type=int, default=8192)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--hot-copies", type=int, default=0)
    parser.add_argument("--bands", type=int, default=8)
    parser.add_argument("--attachment-bytes", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--standalone-only", action="store_true")
    mode.add_argument("--chained-only", action="store_true")
    parser.add_argument("--shuffle-checkpoint-rows", action="store_true")
    parser.add_argument(
        "--extra-pythonpath",
        type=lambda value: Path(value).resolve(),
        action="append",
        default=[],
    )
    options = parser.parse_args()
    if options.attachment_bytes < 0 or options.attachment_bytes % 2:
        parser.error("--attachment-bytes must be a nonnegative even integer")
    if min(options.copies, options.bands) < 1 or options.hot_copies < 0:
        parser.error("--copies and --bands must be positive, and --hot-copies must be nonnegative")
    if options.worker:
        worker(options.worker, options.cpus, options.shuffle_checkpoint_rows)
    elif all((options.before, options.after, options.output)) and min(options.documents, options.pairs) > 0:
        main(options)
    else:
        parser.error("Provide --before, --after, --output and positive workload sizes")
