"""Measure MinHash cache writes with and without a wide passthrough column."""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest, run


def input_table(source, rows, payload_bytes):
    with pq.ParquetFile(source) as parquet:
        table = pa.Table.from_batches([next(parquet.iter_batches(batch_size=rows))])
    if len(table) != rows:
        raise ValueError(f"Expected {rows} rows, found {len(table)}")
    if payload_bytes:
        # Model a passthrough field using deterministic ASCII at a fixed size.
        values = [key.ljust(payload_bytes, "_") for key in table["id"].to_pylist()]
        table = table.append_column("raw_metadata", pa.array(values))
    return table


def signature_cache(directory):
    files = {}
    for path in sorted(directory.rglob("cache-*.arrow")):
        with pa.memory_map(str(path), "r") as source:
            names = pa.ipc.open_stream(source).schema.names
        if "__dj__minhash" in names:
            files[str(path.relative_to(directory))] = {"bytes": path.stat().st_size, "schema": names}
    if not files:
        raise ValueError(f"No MinHash cache files in {directory}")
    return files


def load_seconds(job):
    lines = (job / "cli.log").read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(line[:23] for line in lines if "Loading dataset from dataset builder" in line)
    ready = next(line[:23] for line in lines if "EVENT[job_start]" in line)
    return (datetime.fromisoformat(ready) - datetime.fromisoformat(start)).total_seconds()


def verify_cross_version_cache(args, root, source, expected):
    def snapshot(directory):
        entries = signature_cache(directory)
        return {
            name: {**entry, "modified_ns": (directory / name).stat().st_mtime_ns} for name, entry in entries.items()
        }

    comparisons = []
    for cold, warm in (("before", "after"), ("after", "before")):
        directory = root / f"cross-version-{cold}-to-{warm}"
        directory.mkdir()
        jobs = []
        for arm in (cold, warm):
            measurement = run(
                getattr(args, arm), source, directory / arm, args.workers, args.rows, [], use_cache=True, trace_num=32
            )
            if (measurement["retained"], measurement["trace"]) != expected:
                raise ValueError(f"Output changed on the cross-version cache replay in {directory}")
            jobs.append(measurement)
            current = snapshot(directory)
            if arm == cold:
                original = current
            elif original != current:
                raise ValueError(f"The {warm} checkout replaced the signature cache in {directory}")
        comparisons.append({"cold_checkout": cold, "warm_checkout": warm, "runs": jobs, "cache_files": original})
    return comparisons


def measure(args, label, payload_bytes):
    root = args.output / label
    root.mkdir()
    source = root / "input.parquet"
    pq.write_table(input_table(args.source, args.rows, payload_bytes), source, row_group_size=4096)
    hashes = None
    runs = {"before": [], "after": []}
    for pair in range(args.pairs):
        order = ("before", "after") if pair % 2 == 0 else ("after", "before")
        for arm in order:
            directory = root / f"pair-{pair}-{arm}"
            directory.mkdir()
            for state in ("cold", "warm"):
                result = run(
                    getattr(args, arm),
                    source,
                    directory / state,
                    args.workers,
                    args.rows,
                    [],
                    use_cache=True,
                    trace_num=32,
                )
                outputs = result["retained"], result["trace"]
                if hashes is None:
                    hashes = outputs
                if outputs != hashes:
                    raise ValueError(f"Output changed in {label} pair {pair}, {arm} {state}")
                cache = signature_cache(directory)
                if state == "cold":
                    cold_cache = cache
                elif cold_cache != cache:
                    raise ValueError(f"Warm job wrote a new signature file in {directory}")
                result["cache_bytes"] = sum(entry["bytes"] for entry in cache.values())
                result["cache_schemas"] = [entry["schema"] for entry in cache.values()]
                result["dataset_load_seconds"] = load_seconds(directory / state)
                runs[arm].append({"pair": pair, "cache_state": state, **result})
                print(label, arm, pair, state, json.dumps(result), flush=True)
    metrics = (
        "seconds",
        "rows_per_second",
        "peak_process_tree_rss_mib",
        "before_clustering_seconds",
        "dataset_load_seconds",
        "cache_bytes",
    )
    return {
        "input_sha256": digest(source)["sha256"],
        "payload_bytes_per_row": payload_bytes,
        "runs": runs,
        **(
            {"cross_version_cache": verify_cross_version_cache(args, root, source, hashes)}
            if args.verify_cross_version_cache
            else {}
        ),
        **{
            f"{state}_medians": {
                arm: {key: median(run[key] for run in samples if run["cache_state"] == state) for key in metrics}
                for arm, samples in runs.items()
            }
            for state in ("cold", "warm")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "output", "before", "after"):
        parser.add_argument(f"--{option}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--payload-bytes", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--verify-cross-version-cache", action="store_true")
    settings = parser.parse_args()
    if min(settings.rows, settings.payload_bytes, settings.workers, settings.pairs) < 1:
        parser.error("Rows, payload size, workers, and pairs must be positive")
    settings.output.mkdir(parents=True)
    report = {
        "source_sha256": digest(settings.source)["sha256"],
        "rows": settings.rows,
        "workers": settings.workers,
        "trace_budget": 32,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=getattr(settings, arm), text=True).strip()
            for arm in ("before", "after")
        },
        "workloads": {},
    }
    for label, payload_bytes in (("wide", settings.payload_bytes), ("narrow", 0)):
        report["workloads"][label] = measure(settings, label, payload_bytes)
        (settings.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
