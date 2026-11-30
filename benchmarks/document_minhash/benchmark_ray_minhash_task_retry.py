"""Inject a retry after a hash task submits bands for automatically assigned UIDs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
from benchmark_multilingual import digest
from benchmark_ray_bts_recipe import checksum, document_lines
from benchmark_ray_minhash_checkpoints import make_input


def worker(args):
    import ray

    from data_juicer.core.executor.ray_executor import TempDirManager
    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import RayBTSMinhashDeduplicator

    @ray.remote(num_cpus=0)
    class CaptureAttempts:
        def __init__(self):
            self.history = {}
            self.failed_task = None

        def record(self, task, uids):
            self.history.setdefault(task, []).append(list(uids))
            if self.failed_task is not None:
                return False
            self.failed_task = task
            return True

        def failed_attempts(self):
            return self.history[self.failed_task]

    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        attempts = CaptureAttempts.remote()

        class RetryOneHashTask(RayBTSMinhashDeduplicator):
            def _get_map_batches_kwargs(self):
                return super()._get_map_batches_kwargs() | {
                    "batch_size": 1024,
                    "max_retries": 1,
                    "retry_exceptions": True,
                }

            def calc_minhash(self, text_list, uid_list):
                super().calc_minhash(text_list, uid_list)
                task = ray.get_runtime_context().get_task_id()
                if ray.get(attempts.record.remote(task, uid_list)):
                    raise RuntimeError("injected failure after submitting MinHash bands")

        job_temp = args.output / ".tmp" / ray.get_runtime_context().get_job_id()
        source = ray.data.read_parquet(args.input.as_posix(), override_num_blocks=12)
        op = RetryOneHashTask(
            work_dir=str(args.output),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        with TempDirManager(str(job_temp)):
            op.run(source).write_parquet((args.output / "retained").as_posix())
        records = ray.get(attempts.failed_attempts.remote())
        if len(records) < 2:
            raise RuntimeError("Did not see the failed task replay")
        result = {"batch_sizes": [len(uids) for uids in records[:2]], "same_uids_on_retry": records[0] == records[1]}
        (args.output / "attempt.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    finally:
        ray.shutdown()


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    make_input(source, 4096)
    table = pq.read_table(source)
    expected = {row["id"]: row for row in table.to_pylist()}
    oracle = sorted(document_lines(expected.values()))
    report = {
        "input_rows": table.num_rows,
        "input_sha256": digest(source)["sha256"],
        "expected_rows": len(oracle),
        "expected_sha256": checksum(oracle),
        "runs": {},
    }
    for label, checkout in (("before", args.before), ("after", args.after)):
        folder = args.output / label
        folder.mkdir()
        log = folder / "recipe.log"
        env = os.environ | {
            "PYTHONPATH": str(checkout),
            "RAY_TMPDIR": str(folder),
            "RAY_DEDUP_LOGS": "0",
            "PYTHONUTF8": "1",
        }
        argv = [sys.executable, __file__, "--input", str(source), "--output", str(folder)]
        with log.open("wb") as stream:
            start = perf_counter()
            task = subprocess.run(argv, env=env, cwd=checkout, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = perf_counter() - start
        if task.returncode:
            raise RuntimeError(f"Task retry replay exited with status {task.returncode}. See {log}.")
        rows = pq.read_table(folder / "retained").to_pylist()
        lines = sorted(document_lines(rows))
        result = json.loads((folder / "attempt.json").read_text(encoding="utf-8"))
        result.update(
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
            seconds=elapsed,
            retained_rows=len(lines),
            missing_ids=len(expected.keys() - {row["id"] for row in rows}),
            matches_oracle=lines == oracle,
            retained_sha256=checksum(lines),
        )
        if label == "after" and not (result["matches_oracle"] and result["same_uids_on_retry"]):
            raise RuntimeError(f"Retry did not preserve the expected records or UIDs. See {log}.")
        report["runs"][label] = result
        print(label, json.dumps(result), flush=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=name == "output")
    args = parser.parse_args()
    if args.input is not None:
        worker(args)
    else:
        if args.before is None or args.after is None:
            parser.error("provide --before and --after")
        main(args)
