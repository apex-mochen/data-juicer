"""Replay a partial Ray stats write and retry across four contamination review jobs."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD
from benchmark_review_suite_reservations import review


def parts(manifest):
    return [manifest.parent / record["path"] for record in json.loads(manifest.read_bytes())["shards"]]


def run(args):
    import ray

    from data_juicer.core.data.ray_dataset import RayDataset
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    def export(source, path, publish, consume=True):
        dataset = RayDataset(ray.data.read_parquet(source.as_posix()), auto_op_parallelism=False)
        op = BenchmarkContaminationFilter(
            benchmark_path=args.reference.as_posix(),
            threshold=THRESHOLD,
            record_score_provenance=True,
            batch_mode=True,
            batch_size=256,
            num_proc=2,
            index_cache_dir=(args.output / "index-cache").as_posix(),
            stats_export_path=path.as_posix(),
            stats_export_columns=["id", "text"],
            stats_export_reuse_scored=True,
            stats_export_manifest=publish,
        )
        retained = dataset.process(op)
        return retained.data.count() if consume else 0

    def queue(manifests, tag, *, verify=True):
        duration, records = review(
            args.checkout,
            args.output,
            tag,
            manifests,
            319,
            {},
            unique_id_key="id",
            payload_columns=["id", "text"],
            use_manifests=verify,
        )
        assert len(records) == 319
        return duration["seconds"], records

    args.output.mkdir(parents=True)
    ray.init(
        address="local", num_cpus=2, include_dashboard=False, logging_level="ERROR", object_store_memory=4 * 2**30
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        roots = [args.output / f"job-{i:02}.parquet" for i in range(len(args.inputs))]
        manifests = [root / "manifest.json" for root in roots]
        retained = [export(source, root, True) for source, root in zip(args.inputs, roots, strict=True)]
        first_time, first_queue = queue(manifests, "initial")
        direct_time, direct_queue = queue(
            [part for manifest in manifests for part in parts(manifest)], "direct", verify=False
        )
        assert first_queue.equals(direct_queue)

        retry_index = 1
        manifest = manifests[retry_index]
        before = manifest.read_bytes()
        first_parts = parts(manifest)
        stored = manifest.parent / "previous-manifest.json"
        stored.write_bytes(before)
        legacy = args.output / "legacy.parquet"
        legacy.mkdir()
        for part in first_parts:
            shutil.copyfile(part, legacy / part.name)

        write = ray.data.Dataset.write_parquet

        def partial_write(data, path):
            write(data.limit(512), path)
            raise OSError("Injected failure after writing 512 scored rows")

        with patch.object(ray.data.Dataset, "write_parquet", new=partial_write):
            for root, publish in ((legacy, False), (roots[retry_index], True)):
                try:
                    export(args.inputs[retry_index], root, publish, consume=False)
                except OSError as error:
                    assert str(error) == "Injected failure after writing 512 scored rows"
                else:
                    raise AssertionError("The write failure did not surface")

        legacy_ids = pq.read_table(sorted(legacy.glob("*.parquet")), columns=["id"])["id"].to_pylist()
        legacy_duplicates = sum(count - 1 for count in Counter(legacy_ids).values())
        assert legacy_duplicates == 512
        assert manifest.read_bytes() == before
        failed_time, failed_queue = queue(manifests, "after-failure")
        assert failed_queue.equals(first_queue)

        assert export(args.inputs[retry_index], roots[retry_index], True) == retained[retry_index]
        new_parts = parts(manifest)
        assert set(new_parts).isdisjoint(first_parts)
        assert pq.read_table(new_parts).equals(pq.read_table(first_parts))
        latest_time, latest_queue = queue(manifests, "after-retry")
        assert latest_queue.equals(first_queue)
        manifests[retry_index] = stored
        previous_time, previous_queue = queue(manifests, "previous-snapshot")
        assert previous_queue.equals(first_queue)
        results = {
            "integration_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
            ).strip(),
            "input_rows": sum(pq.read_metadata(path).num_rows for path in args.inputs),
            "input_rows_per_job": [pq.read_metadata(path).num_rows for path in args.inputs],
            "retained_rows": sum(retained),
            "review_rows": len(first_queue),
            "failed_retry_rows_written": 512,
            "legacy_duplicate_ids_after_partial_write": legacy_duplicates,
            "manifest_preserved_after_failure": True,
            "score_tables_equal_after_successful_retry": True,
            "all_review_queues_equal_in_order": True,
            "review_seconds": {
                "initial": first_time,
                "direct": direct_time,
                "after_failure": failed_time,
                "after_retry": latest_time,
                "previous_snapshot": previous_time,
            },
        }
        (args.output / "ray-score-retry-results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(results), flush=True)
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs=4, required=True, type=lambda value: Path(value).resolve())
    for name in ("checkout", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
