"""Replay two native MinHash stages with a retry and a reordered final checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines
from replay_ray_cpp_minhash_task_retry import InjectedHashFailure, text_digest


def fixture(path, documents):
    raw, originals, normalized = [], [], []
    for row in range(documents):
        text = hashlib.shake_256(str(row).encode("ascii")).hexdigest(24)
        tokens = [text[i : i + 4] for i in range(0, len(text), 4)]
        canonical = {"id": row, "text": " ".join(tokens)}
        normalized.append(canonical)
        for separator in ("\t", "\u00a0"):
            variant = {"id": row, "text": separator.join(tokens)}
            originals.append(variant)
            raw.extend([variant, variant])
    table = pa.Table.from_pylist(raw)
    pq.write_table(table, path, row_group_size=1024)
    return table, sorted(document_lines(originals)), normalized


def output_metrics(path, oracle):
    lines = sorted(document_lines(pq.read_table(path).to_pylist()))
    return {
        "exported_rows": len(lines),
        "matches_oracle": lines == oracle,
        "missing_full_records": len(set(oracle) - set(lines)),
        "extra_duplicate_rows": len(lines) - len(set(lines)),
        "retained_multiset_sha256": checksum(lines),
        "expected_multiset_sha256": checksum(oracle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect", choices=("legacy", "uid_only", "integrated"), required=True)
    parser.add_argument("--documents", type=int, default=2048)
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True)
    source_path = work / "input.parquet"
    if args.documents < 512:
        parser.error("--documents must provide at least 1,024 second-stage inputs")
    table, first_oracle, expected = fixture(source_path, args.documents)
    target_texts = [row["text"] for row in expected for _ in range(2)][:1024]
    target = text_digest(target_texts)
    second_oracle = sorted(document_lines(expected))

    sys.path.insert(0, str(Path.cwd()))
    import ray

    from data_juicer.core.executor.ray_executor import TempDirManager
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as module
    from data_juicer.ops.mapper.whitespace_normalization_mapper import (
        WhitespaceNormalizationMapper,
    )

    @ray.remote(num_cpus=0)
    class Attempts:
        def __init__(self):
            self.attempts = {}

        def record(self, task, uids):
            history = self.attempts.setdefault(task, [])
            history.append(uids)
            return sum(map(len, self.attempts.values())) == 1

        def history(self):
            return next(iter(self.attempts.values()), [])

    ray.init(
        address="local",
        num_cpus=8,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        context = ray.data.DataContext.get_current()
        context.execution_options.preserve_order = True
        context.actor_task_retry_on_errors = [InjectedHashFailure]
        attempts = Attempts.remote()
        base = module.MinhashCalculator

        class RetryAfterBandSubmission(base):
            def calc_minhash(self, text_list, uids, thread_num=4):
                super().calc_minhash(text_list, uids, thread_num=thread_num)
                if text_digest(text_list.to_pylist()) != target:
                    return
                if isinstance(uids, int):
                    uids = list(range(uids, uids + len(text_list)))
                task = ray.get_runtime_context().get_task_id()
                if ray.get(attempts.record.remote(task, uids)):
                    raise InjectedHashFailure("Injected second-stage retry after native bands were submitted")

        mapper = WhitespaceNormalizationMapper()

        def normalize(batch):
            return pa.Table.from_pydict(mapper.process_batched(batch.to_pydict()))

        def permute_rows(batch):
            return batch.take(pa.array(np.random.default_rng(917).permutation(len(batch))))

        original_read = ray.data.read_parquet
        original_map = ray.data.Dataset.map_batches

        def read_second_checkpoint(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and ".tmp" in Path(path).parts:
                kwargs["override_num_blocks"] = 1
                dataset = original_read(path, *args, **kwargs)
                if kwargs.get("columns") is None:
                    return dataset.map_batches(permute_rows, batch_format="pyarrow", batch_size=1024)
                return dataset
            return original_read(path, *args, **kwargs)

        def control_hash(task_dataset, fn, *args, **kwargs):
            if fn is RetryAfterBandSubmission:
                kwargs.update(batch_size=1024, max_task_retries=1)
            return original_map(task_dataset, fn, *args, **kwargs)

        operator = module.RayBTSMinhashCppDeduplicator(
            work_dir=str(work),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        checkpoint_root = work / ".tmp" / ray.get_runtime_context().get_job_id()
        with TempDirManager(str(checkpoint_root)):
            first = operator.run(ray.data.from_arrow(table))
            normalized = first.map_batches(normalize, batch_format="pyarrow").sort("id").repartition(1).materialize()
            normalized_lines = sorted(document_lines(normalized.take_all()))
            assert normalized_lines == sorted(second_oracle * 2)
            with (
                patch.object(module, "MinhashCalculator", RetryAfterBandSubmission),
                patch.object(ray.data, "read_parquet", read_second_checkpoint),
                patch.object(ray.data.Dataset, "map_batches", control_hash),
            ):
                second = operator.run(normalized)
                second.write_parquet((work / "stage-two").as_posix())
            first.write_parquet((work / "stage-one-lazy").as_posix())

        replay = ray.get(attempts.history.remote())
        assert len(replay) == 2 and all(len(uids) == 1024 for uids in replay), "The selected hash batch did not retry"
        report = {
            "input_rows": table.num_rows,
            "input_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "second_stage_input_rows": len(normalized_lines),
            "retry_text_batch_sha256": target,
            "retried_batch_rows": [len(uids) for uids in replay],
            "retry_reused_all_uids": replay[0] == replay[1],
            "checkpoint_files_cleaned": not list(checkpoint_root.glob("**/*.parquet")),
            "stage_one_materialized_after_stage_two": output_metrics(work / "stage-one-lazy", first_oracle),
            "stage_two_after_retry_and_permutation": output_metrics(work / "stage-two", second_oracle),
        }
        (work / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        assert report["stage_one_materialized_after_stage_two"]["matches_oracle"]
        assert report["checkpoint_files_cleaned"]
        assert report["retry_reused_all_uids"] == (args.expect != "legacy")
        assert report["stage_two_after_retry_and_permutation"]["matches_oracle"] == (args.expect == "integrated")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
