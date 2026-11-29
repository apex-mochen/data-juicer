"""Replay the Ray dataset runtime fallback after MinHash's merge completes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest
from benchmark_ray_bts_recipe import checksum, document_lines
from benchmark_ray_minhash_checkpoints import make_input


def child(args):
    import ray

    from data_juicer.core.data.ray_dataset import RayDataset
    from data_juicer.core.executor.ray_executor import TempDirManager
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
        base = RayBTSMinhashDeduplicatorWithUid if args.mode == "provided" else RayBTSMinhashDeduplicator
        attempts = []
        actor_sets = []

        class FailAfterMerge(base):
            def merge(self):
                actors = self.union_find_list + self.remote_edge_buffers
                actor_sets.append({actor._actor_id.hex() for actor in actors})
                using_runtime_env = self.runtime_env is not None
                attempt = {"with_runtime_env": using_runtime_env, "merge_completed": False}
                attempts.append(attempt)
                super().merge()
                attempt["merge_completed"] = True
                if using_runtime_env:
                    raise RuntimeError("injected failure after merging MinHash bands")

        work_dir = args.output / "work"
        job_temp = work_dir / ".tmp" / ray.get_runtime_context().get_job_id()
        runtime_env = None if args.scenario == "control" else {"env_vars": {"MINHASH_FALLBACK_TEST": "1"}}
        operator = FailAfterMerge(
            work_dir=str(work_dir),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
            runtime_env=runtime_env,
        )
        ds = RayDataset(ray.data.read_parquet(args.input.as_posix(), override_num_blocks=8), auto_op_parallelism=False)
        error_kind = None
        try:
            with TempDirManager(str(job_temp)):
                ds.process(operator).data.write_parquet((args.output / "retained").as_posix())
        except ray.exceptions.RayTaskError as error:
            if args.scenario != "old" or not isinstance(error.cause, TypeError):
                raise
            error_kind = type(error.cause).__name__
        if args.scenario == "old" and error_kind is None:
            raise RuntimeError("The previous operator unexpectedly recovered from the injected merge failure")
        result = {
            "attempts": attempts,
            "actors_shared_between_attempts": len(actor_sets[0] & actor_sets[1]) if len(actor_sets) == 2 else None,
            "runtime_env_restored": operator.runtime_env == runtime_env,
            "job_temp_removed": not job_temp.exists(),
            "terminal_error_type": error_kind,
        }
        (args.output / "state.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()


def measure(args, mode, scenario, checkout, source, expected):
    name = f"{mode}-{scenario}"
    for attempt in range(2):
        label = name if not attempt else name + "-startup-retry"
        folder = args.output / label
        folder.mkdir()
        log = folder / "recipe.log"
        command = [
            sys.executable,
            __file__,
            "--scenario",
            scenario,
            "--mode",
            mode,
            "--input",
            str(source),
            "--output",
            str(folder),
        ]
        env = os.environ | {
            "PYTHONPATH": str(checkout),
            "RAY_TMPDIR": str(folder),
            "RAY_DEDUP_LOGS": "0",
            "PYTHONUTF8": "1",
        }
        with log.open("wb") as stream:
            start = perf_counter()
            worker = subprocess.run(command, cwd=checkout, env=env, stdout=stream, stderr=subprocess.STDOUT)
            seconds = perf_counter() - start
        if not worker.returncode:
            break
        messages = log.read_text(encoding="utf-8", errors="replace")
        startup_error = "Failed to register worker to Raylet" in messages or "node timed out during startup" in messages
        if attempt or not startup_error or "MinHash time = " in messages:
            raise RuntimeError(f"Worker exited with status {worker.returncode}. See {log}.")
    result = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    lines = []
    if scenario != "old":
        lines = sorted(document_lines(pq.read_table(folder / "retained").to_pylist()))
        if lines != expected:
            raise RuntimeError(f"Export differs from its complete-record oracle. See {log}.")
    return result | {
        "seconds": seconds,
        "exported_records": len(lines),
        "export_sha256": checksum(lines) if scenario != "old" else None,
        "ray_startup_retry": bool(attempt),
    }


def main(args):
    args.output.mkdir(parents=True)
    assigned = args.output / "assigned.parquet"
    make_input(assigned, 4096)
    table = pq.read_table(assigned)
    originals = {row["id"]: row for row in table.to_pylist()}
    expected = sorted(document_lines(originals.values()))
    provided = args.output / "provided.parquet"
    with_uids = table.append_column("__dj__uid", pa.array(range(len(table)), type=pa.int64()))
    pq.write_table(with_uids, provided, row_group_size=1024)
    report = {
        "input_rows": len(table),
        "expected_records": len(expected),
        "expected_sha256": checksum(expected),
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in {"before": args.before, "after": args.after}.items()
        },
        "modes": {},
    }
    for mode, source in (("assigned", assigned), ("provided", provided)):
        mode_report = {"input_sha256": digest(source)["sha256"]}
        report["modes"][mode] = mode_report
        for scenario, checkout in (("old", args.before), ("fallback", args.after), ("control", args.after)):
            measured = measure(args, mode, scenario, checkout, source, expected)
            mode_report[scenario] = measured
            print(mode, scenario, json.dumps(measured), flush=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=name == "output")
    parser.add_argument("--scenario", choices=("old", "fallback", "control"))
    parser.add_argument("--mode", choices=("assigned", "provided"))
    args = parser.parse_args()
    if args.scenario:
        child(args)
    else:
        if args.before is None or args.after is None:
            parser.error("provide --before and --after")
        main(args)
