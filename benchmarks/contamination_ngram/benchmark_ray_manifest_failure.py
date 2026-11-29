"""Compare completed Ray shard retries when replacing the manifest fails."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
from benchmark_ngram_cli import sha256
from benchmark_review_suite_reservations import review


def shard_records(manifest):
    return json.loads(manifest.read_bytes())["shards"]


def replay(args):
    sys.path.insert(0, str(args.checkout))
    import ray

    from data_juicer.core.data.ray_dataset import _write_scored_parquet_with_manifest

    args.output.mkdir(parents=True)
    records = shard_records(args.source_manifest)
    sources = [args.source_manifest.parent / entry["path"] for entry in records]
    for path, entry in zip(sources, records, strict=True):
        assert pq.read_metadata(path).num_rows == entry["rows"]
        assert sha256(path) == entry["sha256"]
    expected = pq.read_table(sources)
    scores = args.output / "scores.parquet"
    manifest = scores / "manifest.json"

    def build_queue(pointer, tag):
        measured, queue = review(
            args.checkout,
            args.output,
            tag,
            [pointer],
            319,
            {},
            unique_id_key="id",
            payload_columns=["id", "text"],
            use_manifests=True,
        )
        assert len(queue) == 319
        return measured["seconds"], queue

    config = ray.data.DataContext.get_current().execution_options
    config.preserve_order = True
    ray.init(address="local", num_cpus=2, include_dashboard=False, logging_level="ERROR", object_store_memory=2**30)
    try:
        data = ray.data.read_parquet([p.as_posix() for p in sources], override_num_blocks=len(sources)).materialize()

        def publish():
            _write_scored_parquet_with_manifest(data, str(scores))

        publish()
        saved = scores / "snapshot.json"
        saved.write_bytes(manifest.read_bytes())
        initial = set(scores.glob("scored-*"))
        initial_time, original_queue = build_queue(manifest, "initial")
        replace = os.replace
        writes = []

        def reject_manifest(source, destination):
            if Path(destination) == manifest:
                pending = shard_records(Path(source))
                assert sum(entry["rows"] for entry in pending) == expected.num_rows
                writes.append(sum((scores / entry["path"]).stat().st_size for entry in pending))
                raise PermissionError("Injected manifest replace failure")
            return replace(source, destination)

        failed = []
        with patch.object(os, "replace", side_effect=reject_manifest):
            for _ in range(args.failures):
                start = perf_counter()
                try:
                    publish()
                except PermissionError as error:
                    if str(error) != "Injected manifest replace failure":
                        raise
                else:
                    raise AssertionError("The manifest was not rejected")
                residual = set(scores.glob("scored-*")) - initial
                failed.append(
                    {
                        "seconds": perf_counter() - start,
                        "written_bytes": writes[-1],
                        "unpublished_generations": len(residual),
                        "unpublished_bytes": sum(p.stat().st_size for root in residual for p in root.glob("*.parquet")),
                    }
                )
                assert manifest.read_bytes() == saved.read_bytes()

        failed_time, failed_queue = build_queue(manifest, "failed")
        start = perf_counter()
        publish()
        retry_time = perf_counter() - start
        latest_time, latest_queue = build_queue(manifest, "retry")
        previous_time, previous_queue = build_queue(saved, "saved")
        assert all(
            queue.equals(original_queue, check_metadata=True) for queue in (failed_queue, latest_queue, previous_queue)
        )
        for pointer in (manifest, saved):
            exported = pq.read_table([scores / entry["path"] for entry in shard_records(pointer)])
            assert exported.equals(expected)
        results = {
            "checkout": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip(),
            "source_sha256": [entry["sha256"] for entry in records],
            "input_rows": expected.num_rows,
            "review_rows": len(original_queue),
            "scores_and_ordered_queues_equal": True,
            "failed_replacements": failed,
            "successful_retry_seconds": retry_time,
            "review_seconds": {
                "initial": initial_time,
                "failed": failed_time,
                "retry": latest_time,
                "saved": previous_time,
            },
        }
        (args.output / "result.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "source-manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--failures", type=int, default=3)
    replay(parser.parse_args())
