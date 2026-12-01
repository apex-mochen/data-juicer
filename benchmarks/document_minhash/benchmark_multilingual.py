"""Benchmark Data-Juicer's regular CLI on a fixed multilingual MinHash workload."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 29
MEASUREMENTS = (
    "seconds",
    "rows_per_second",
    "peak_process_tree_rss_mib",
    "before_clustering_seconds",
    "clustering_and_sampling_seconds",
    "trace_and_cleanup_seconds",
    "dataset_export_seconds",
)


def digest(path):
    checksum = hashlib.sha256()
    lines = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
            lines += block.count(b"\n")
    return {"sha256": checksum.hexdigest(), "lines": lines, "bytes": path.stat().st_size}


def read_corpora(qqp, gsm8k, paws_x):
    pairs = pq.read_table(qqp, columns=["question1", "question2"]).to_pylist()
    questions = [json.loads(line) for line in gsm8k.read_text(encoding="utf-8").splitlines() if line.strip()]
    chinese = pq.read_table(paws_x, columns=["sentence1", "sentence2"]).to_pylist()
    rows = {}
    for name, source, fields in (
        ("qqp", pairs, ("question1", "question2")),
        ("gsm8k", questions, ("question", "answer")),
        ("paws-x-zh", chinese, ("sentence1", "sentence2")),
    ):
        rows[name] = [
            {"id": f"{name}:{index}", "domain": name, "text": "\n".join(row[field] for field in fields)}
            for index, row in enumerate(source)
            if all(isinstance(row[field], str) for field in fields) and any(row[field].strip() for field in fields)
        ]
    return rows


def prepare(directory, sources, divisor):
    records = [row for rows in sources.values() for row in rows[: len(rows) // divisor]]
    random.Random(SEED).shuffle(records)
    path = directory / "input.parquet"
    pq.write_table(pa.Table.from_pylist(records), path, row_group_size=8192)
    fingerprint = digest(path)
    return path, {
        "rows": len(records),
        "domains": dict(Counter(row["domain"] for row in records)),
        "median_characters": median(len(row["text"]) for row in records),
        "input": {key: fingerprint[key] for key in ("sha256", "bytes")},
    }


def stage_times(log_path):
    messages = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    def timestamp(marker):
        line = next(message for message in messages if marker in message and len(message) >= 23)
        return datetime.fromisoformat(line[:23])

    start = timestamp("Processing data with DAG monitoring")
    cluster = timestamp(" - Start clustering for ")
    keep = next(line for line in messages if "samples after MinHash dedup." in line and " - Keep " in line)
    trace = datetime.fromisoformat(keep[:23])
    export = timestamp("Exporting dataset to disk...")
    complete = timestamp("EVENT[job_complete]")
    return {
        "before_clustering_seconds": (cluster - start).total_seconds(),
        "clustering_and_sampling_seconds": (trace - cluster).total_seconds(),
        "trace_and_cleanup_seconds": (export - trace).total_seconds(),
        "dataset_export_seconds": (complete - export).total_seconds(),
    }


def run(
    checkout,
    source,
    job,
    workers,
    row_count,
    extra_pythonpath,
    *,
    use_cache=False,
    tokenization="character",
    operator="document_minhash_deduplicator",
    operator_args=None,
    trace_num=10**12,
    measure_trace_rss=False,
    cache_directory=None,
    read_stage_times=stage_times,
    pipeline=None,
    trace_operators=None,
    entry_args=("tools/process_data.py",),
):
    job.mkdir()
    destination = job / "retained.jsonl"
    recipe = job.with_suffix(".yaml")
    if operator_args is None:
        operator_args = {
            "tokenization": tokenization,
            "window_size": 10,
            "num_permutations": 128,
            "jaccard_threshold": 0.7,
        }
    recipe.write_text(
        json.dumps(
            {
                "project_name": "minhash-multilingual",
                "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
                "load_dataset_kwargs": {"num_proc": 1},
                "export_path": destination.as_posix(),
                "work_dir": job.as_posix(),
                "job_id": job.name,
                "np": workers,
                "auto_op_parallelism": False,
                "use_cache": use_cache,
                "cache_compress": None,
                "open_tracer": True,
                "op_list_to_trace": list(trace_operators) if trace_operators is not None else [],
                "trace_num": trace_num,
                "process": [{operator: operator_args}] if pipeline is None else pipeline,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(path) for path in [*extra_pythonpath, checkout]),
        "HF_DATASETS_CACHE": str(cache_directory or job.parent / "reader-cache"),
    }
    log_path = job / "cli.log"
    peak = 0
    missed_samples = 0
    rss_samples = []
    command = [sys.executable, *entry_args, "--config", str(recipe)]
    with log_path.open("wb") as log:
        started = perf_counter()
        child = subprocess.Popen(command, env=environment, cwd=checkout, stdout=log, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            rss = 0
            try:
                for member in [process, *process.children(recursive=True)]:
                    try:
                        rss += member.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            except OSError:
                # A transient process-list failure must not abandon the CLI job.
                missed_samples += 1
                sleep(0.05)
                continue
            peak = max(peak, rss)
            if measure_trace_rss:
                rss_samples.append((datetime.now(), rss))
            sleep(0.05)
        seconds = perf_counter() - started
        if child.returncode:
            raise RuntimeError(f"{job.name} exited {child.returncode}. See {log_path}.")
    traced = trace_operators if trace_operators is not None else (name for item in pipeline or () for name in item)
    result = {
        "seconds": seconds,
        "rows_per_second": row_count / seconds,
        "peak_process_tree_rss_mib": peak / 2**20,
        "missed_rss_samples": missed_samples,
        **read_stage_times(log_path),
        "retained": digest(destination),
        "trace": (
            digest(job / f"trace/duplicate-{operator}.jsonl")
            if pipeline is None
            else {name: digest(job / f"trace/duplicate-{name}.jsonl") for name in traced}
        ),
    }
    if measure_trace_rss:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        clustered = next(
            line[:23] for line in lines if "clusters that includes multiple near-duplicate samples" in line
        )
        export = next(line[:23] for line in lines if "Exporting dataset to disk..." in line)
        start, end = map(datetime.fromisoformat, (clustered, export))
        collision_start = datetime.fromisoformat(next(line[:23] for line in lines if "Start clustering for " in line))
        collision = [rss for timestamp, rss in rss_samples if collision_start <= timestamp < start]
        phase = [rss for timestamp, rss in rss_samples if start <= timestamp < end]
        result["peak_collision_scan_rss_mib"] = max(collision) / 2**20 if collision else None
        result["peak_trace_rss_mib"] = max(phase) / 2**20 if phase else None
        result["after_collision_through_trace_seconds"] = (end - start).total_seconds()
    return result


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = {name: getattr(args, name).resolve(strict=True) for name in ("qqp", "gsm8k", "paws_x")}
    corpora = read_corpora(**paths)
    checkouts = {"before": args.before.resolve(strict=True), "after": args.after.resolve(strict=True)}
    report = {
        "sources": {name: {"file": item.name, "sha256": digest(item)["sha256"]} for name, item in paths.items()},
        "revisions": {
            key: subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=path).strip()
            for key, path in checkouts.items()
        },
        "workers": args.workers,
        "shuffle_seed": SEED,
        "workloads": {},
    }
    ordered = ("before", "after")
    for name in args.workloads:
        divisor = {"quarter": 4, "full": 1}[name]
        directory = output / name
        directory.mkdir()
        source, summary = prepare(directory, corpora, divisor)
        expected = None
        runs = {label: [] for label in ordered}
        for pair in range(1, args.pairs + 1):
            for label in ordered if pair % 2 else reversed(ordered):
                result = run(
                    checkouts[label],
                    source,
                    directory / f"{name}-{pair}-{label}",
                    args.workers,
                    summary["rows"],
                    args.extra_pythonpath,
                )
                fingerprints = {key: result[key] for key in ("retained", "trace")}
                if expected is None:
                    expected = fingerprints
                assert fingerprints == expected, (name, label, fingerprints, expected)
                runs[label].append(result)
                print(name, pair, label, json.dumps(result), flush=True)
        medians = {
            label: {key: median(sample[key] for sample in samples) for key in MEASUREMENTS}
            for label, samples in runs.items()
        }
        report["workloads"][name] = {"input": summary, "medians": medians, "runs": runs}
        (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "output", "qqp", "gsm8k", "paws-x"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--workloads", nargs="+", choices=("quarter", "full"), default=["quarter", "full"])
    settings = parser.parse_args()
    if settings.workers < 1 or settings.pairs < 1:
        parser.error("--workers and --pairs must be positive")
    benchmark(settings)
