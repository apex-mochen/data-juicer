"""Measure Ray score export projection and scoring reuse through signed Parquet review."""

import argparse
import json
import os
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import STATS
from benchmark_ngram_cli import SEED, THRESHOLD, measure_cli, sha256
from benchmark_review_suite_reservations import review

REVIEW_COLUMNS = ["id", "text"]
FORMATS = ("full", "projected")
REUSE_MODES = ("projected", "reused")
PUBLISH_MODES = ("reused", "published")


def stage_inputs(sources, output, payload_bytes):
    # Use fixed-seed, poorly compressible binary to model large payloads
    # without changing the actual texts, IDs, labels or reference membership.
    generator = random.Random(SEED)
    shards = []
    for index, source in enumerate(sources):
        table = pq.read_table(source)
        media = pa.array([generator.randbytes(payload_bytes) for _ in range(len(table))], type=pa.binary())
        path = output / f"input-{index:02}.parquet"
        pq.write_table(table.append_column("media_bytes", media), path)
        shards.append(path)
    return shards


def run_ray(args):
    import ray
    from ray._private.internal_api import get_memory_info_reply, get_state_from_address

    from data_juicer.core.data.ray_dataset import RayDataset
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    began = perf_counter()
    options = {}
    if args.object_store_mib is not None:
        options["object_store_memory"] = args.object_store_mib * 2**20
        options["object_spilling_directory"] = (args.output / "spill").as_posix()
    context = ray.init(address="local", num_cpus=args.workers, include_dashboard=False, logging_level="ERROR", **options)
    started = perf_counter()
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        data = ray.data.read_parquet([path.as_posix() for path in args.inputs], override_num_blocks=len(args.inputs))
        dataset = RayDataset(data, auto_op_parallelism=False)
        op = BenchmarkContaminationFilter(
            benchmark_path=args.reference.as_posix(),
            threshold=THRESHOLD,
            record_score_provenance=True,
            batch_mode=True,
            batch_size=256,
            num_proc=args.workers,
            stats_export_path=(args.output / "scored.parquet").as_posix(),
            stats_export_columns=REVIEW_COLUMNS if args.mode != "full" else None,
            **({"stats_export_reuse_scored": True} if args.mode in PUBLISH_MODES else {}),
            **({"stats_export_manifest": True} if args.mode == "published" else {}),
        )
        prepared = perf_counter()
        retained = dataset.process(op).data
        scores_written = perf_counter()
        retained.write_parquet((args.output / "retained.parquet").as_posix())
        retained_written = perf_counter()
        memory = get_memory_info_reply(get_state_from_address(context.address_info["gcs_address"])).store_stats
        shutdown_started = perf_counter()
    finally:
        ray.shutdown()
    timings = {
        "ray_startup_seconds": started - began,
        "read_plan_and_index_seconds": prepared - started,
        "score_export_path_seconds": scores_written - prepared,
        "retain_export_path_seconds": retained_written - scores_written,
        "ray_shutdown_seconds": perf_counter() - shutdown_started,
        "spilled_bytes": memory.spilled_bytes_total,
        "restored_bytes": memory.restored_bytes_total,
    }
    (args.output / "ray-timings.json").write_text(json.dumps(timings), encoding="utf-8")


def parquet_parts(path):
    return sorted(path.glob("*.parquet"))


def run_benchmark(args):
    args.output.mkdir(parents=True)
    paths = stage_inputs(args.inputs, args.output, args.payload_bytes)
    query_ids = pq.read_table(paths, columns=["id"])["id"].to_pylist()
    assert len(set(query_ids)) == len(query_ids), "The input must have distinct row IDs"
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join(filter(None, (os.environ.get("PYTHONPATH"), str(args.checkout)))),
        "RAY_DATA_DISABLE_PROGRESS_BARS": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        "DJ_EXECUTOR_TYPE": "ray",
        "PYTHONUTF8": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    runs = []
    expected = None
    modes = REUSE_MODES if args.compare_reuse else FORMATS
    if args.compare_publication:
        modes = PUBLISH_MODES
    object_store = [] if args.object_store_mib is None else ["--object-store-mib", str(args.object_store_mib)]
    for repeat in range(args.repeats):
        order = modes if repeat % 2 == 0 else tuple(reversed(modes))
        for mode in order:
            session = args.output / f"round-{repeat}-{mode}"
            session.mkdir()
            ray_result = measure_cli(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--run-ray",
                    "--mode",
                    mode,
                    "--workers",
                    str(args.workers),
                    "--reference",
                    str(args.reference),
                    "--output",
                    str(session),
                    *object_store,
                    "--inputs",
                    *map(str, paths),
                ],
                args.checkout,
                environment,
                session / "ray.log",
            )
            scored_root = session / "scored.parquet"
            manifest = scored_root / "manifest.json"
            published = mode == "published"
            if published:
                records = json.loads(manifest.read_text(encoding="utf-8"))["shards"]
                scored = [scored_root / entry["path"] for entry in records]
                assert sum(entry["rows"] for entry in records) == len(query_ids)
            else:
                scored = parquet_parts(scored_root)
            total_bytes = sum(path.stat().st_size for path in scored)
            if mode != "full":
                for path in scored:
                    assert set(pq.read_schema(path).names) == {*REVIEW_COLUMNS, STATS}
            review_result, queue = review(
                args.checkout,
                session,
                "review",
                [manifest] if published else scored,
                args.budget,
                {},
                unique_id_key="id",
                payload_columns=REVIEW_COLUMNS,
                use_manifests=published,
            )
            scored_table = pq.read_table(scored, columns=[*REVIEW_COLUMNS, STATS])
            retained = pq.read_table(parquet_parts(session / "retained.parquet"))
            scored_ids = scored_table["id"].to_pylist()
            retained_ids = retained["id"].to_pylist()
            assert scored_ids == query_ids, "Scored rows changed input order or membership"
            assert len(queue) == args.budget
            assert "media_bytes" in retained.column_names
            retained_id_set = set(retained_ids)
            assert retained_ids == [row_id for row_id in scored_ids if row_id in retained_id_set]
            if expected is None:
                expected = scored_table, retained, queue
            assert scored_table.equals(expected[0]), "Ordered scores, payload or provenance differ"
            assert retained.equals(expected[1]), "Ordered retained training rows differ"
            assert queue.equals(expected[2]), "Ordered review records differ"
            elapsed = ray_result["seconds"] + review_result["seconds"]
            scoring_passes = sum(
                "Execution plan" in line and "MapBatches(compute_stats_batched)" in line
                for line in (session / "ray.log").read_text(encoding="utf-8").splitlines()
            )
            if args.compare_reuse:
                assert scoring_passes == (1 if mode == "reused" else 2), "Unexpected number of scoring plans"
            if args.compare_publication:
                assert scoring_passes == 1, "Publication re-executed scoring"
            runs.append(
                {
                    "repeat": repeat,
                    "mode": mode,
                    "ray": ray_result | json.loads((session / "ray-timings.json").read_text(encoding="utf-8")),
                    "review": review_result,
                    "end_to_end_seconds": elapsed,
                    "end_to_end_rows_per_second": len(query_ids) / elapsed,
                    "scored_parquet_bytes": total_bytes,
                    "executed_scoring_plans": scoring_passes,
                    "retained_rows": len(retained),
                    "review_rows": len(queue),
                }
            )
            print(json.dumps(runs[-1]), flush=True)
    report = {
        "integration_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
        ).strip(),
        "input_shards_sha256": [sha256(path) for path in args.inputs],
        "reference_sha256": sha256(args.reference),
        "input_rows": len(query_ids),
        "rows_with_deterministic_synthetic_binary_payload": len(query_ids),
        "synthetic_binary_bytes_per_row": args.payload_bytes,
        "review_budget": args.budget,
        "workers": args.workers,
        "ray_object_store_mib": args.object_store_mib,
        "os": sys.platform,
        "python": sys.version.split()[0],
        "ray_version": version("ray"),
        "pyarrow_version": version("pyarrow"),
        "runs": runs,
        "median": {
            mode: {
                key: median(run[key] for run in runs if run["mode"] == mode)
                for key in ("end_to_end_seconds", "end_to_end_rows_per_second", "scored_parquet_bytes")
            }
            for mode in modes
        },
    }
    (args.output / "ray-score-projection-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=lambda value: Path(value).resolve())
    parser.add_argument("--inputs", type=lambda value: Path(value).resolve(), nargs="+", required=True)
    parser.add_argument("--reference", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--payload-bytes", type=int, default=4096)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--object-store-mib", type=int)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-reuse", action="store_true")
    comparison.add_argument("--compare-publication", action="store_true")
    parser.add_argument("--run-ray", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=(*FORMATS, *PUBLISH_MODES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_ray:
        run_ray(args)
    else:
        if not args.checkout:
            parser.error("--checkout is required")
        run_benchmark(args)


if __name__ == "__main__":
    main()
