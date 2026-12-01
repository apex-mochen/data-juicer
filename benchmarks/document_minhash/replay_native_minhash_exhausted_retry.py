"""Check native MinHash cleanup when a hash task exhausts its Ray retries."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines


class InjectedHashFailure(RuntimeError):
    pass


def corpus(prefix, documents, payload_bytes):
    rows = [
        {
            "id": f"{prefix}-{index}",
            "text": hashlib.shake_256(f"{prefix}-text-{index}".encode()).hexdigest(64),
            "payload": hashlib.shake_256(f"{prefix}-payload-{index}".encode()).hexdigest(payload_bytes // 2),
        }
        for index in range(documents)
    ]
    return pa.Table.from_pylist([row for row in rows for _ in range(4)]), sorted(document_lines(rows))


def main(args):
    sys.path.insert(0, str(Path.cwd()))
    import ray

    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    @ray.remote(num_cpus=0)
    class Attempts:
        def __init__(self):
            self.tasks = Counter()

        def record(self, task_id):
            self.tasks[task_id] += 1

        def counts(self):
            return sorted(self.tasks.values())

    args.output.mkdir(parents=True)
    ray.init(
        address="local",
        num_cpus=8,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        op = native.RayBTSMinhashCppDeduplicator(
            work_dir=str(args.output),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        checkpoint_root = args.output / ".tmp" / ray.get_runtime_context().get_job_id()
        sibling_input, sibling_expected = corpus("sibling", 256, 0)
        recovery_input, recovery_expected = corpus("recovery", 256, 0)
        failed_input, _ = corpus("failure", 256, args.payload_bytes)
        sibling_result = op.run(ray.data.from_arrow(sibling_input))
        sibling_paths = set(checkpoint_root.iterdir())
        original = native.MinhashCalculator
        map_batches = ray.data.Dataset.map_batches
        ray.data.DataContext.get_current().actor_task_retry_on_errors = [InjectedHashFailure]
        failures = []

        for _ in range(args.failures):
            attempts = Attempts.remote()

            class FailAfterBands(original):
                def calc_minhash(self, text_list, uids, thread_num=4):
                    super().calc_minhash(text_list, uids, thread_num)
                    ray.get(attempts.record.remote(ray.get_runtime_context().get_task_id()))
                    raise InjectedHashFailure("Native MinHash replay intentionally exhausted")

            def control_batch_size(dataset, fn, *args, **kwargs):
                if fn is FailAfterBands:
                    kwargs.update(batch_size=1024, max_task_retries=1)
                return map_batches(dataset, fn, *args, **kwargs)

            try:
                with (
                    patch.object(native, "MinhashCalculator", FailAfterBands),
                    patch.object(ray.data.Dataset, "map_batches", control_batch_size),
                ):
                    op.run(ray.data.from_arrow(failed_input))
            except Exception as error:
                if "Native MinHash replay intentionally exhausted" not in str(error):
                    raise
            else:
                raise AssertionError("Expected the hash task failure to reach the caller")
            counts = ray.get(attempts.counts.remote())
            assert counts == [2], counts
            ray.kill(attempts)
            current_paths = set(checkpoint_root.iterdir())
            assert sibling_paths <= current_paths, "The failed run deleted the pending sibling checkpoint"
            stale = current_paths - sibling_paths
            sizes = [file.stat().st_size for path in stale for file in path.glob("**/*.parquet")]
            failures.append({"attempts": counts, "stale_directories": len(stale), "stale_parquet_bytes": sum(sizes)})

        recovery_result = op.run(ray.data.from_arrow(recovery_input))
        exports = {}
        for name, result, expected in (
            ("recovery", recovery_result, recovery_expected),
            ("sibling", sibling_result, sibling_expected),
        ):
            output = args.output / f"{name}.parquet"
            result.write_parquet(output.as_posix())
            actual = sorted(document_lines(pq.read_table(output).to_pylist()))
            assert actual == expected, name
            exports[name] = {"records": len(actual), "sha256": checksum(actual)}
        report = {
            "failed_input_rows": len(failed_input),
            "payload_bytes_per_row": args.payload_bytes,
            "failures": failures,
            "exports": exports,
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        assert all(bool(row["stale_directories"]) == (args.expect == "stale") for row in failures)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--expect", choices=("stale", "clean"), required=True)
    parser.add_argument("--payload-bytes", type=int, default=32768)
    parser.add_argument("--failures", type=int, default=3)
    args = parser.parse_args()
    if args.payload_bytes < 0 or args.payload_bytes % 2:
        parser.error("--payload-bytes must be a nonnegative even number")
    if args.failures < 1:
        parser.error("--failures must be positive")
    main(args)
