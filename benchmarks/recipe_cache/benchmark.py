"""Compare a cold and a warm Data-Juicer recipe in separate CLI processes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq

RECIPE = [
    {"whitespace_normalization_mapper": {}},
    {"text_length_filter": {"min_len": 20, "max_len": 4096}},
    {"words_num_filter": {"min_num": 1, "max_num": 1000}},
    {
        "document_minhash_deduplicator": {
            "tokenization": "character",
            "window_size": 10,
            "num_permutations": 128,
            "jaccard_threshold": 0.7,
        }
    },
]


def file_identity(path):
    sha = hashlib.sha256()
    lines = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
            lines += block.count(b"\n")
    return {"sha256": sha.hexdigest(), "lines": lines, "bytes": path.stat().st_size}


def run_job(checkout, source, run_dir, name, overlay):
    root = run_dir / name
    root.mkdir()
    recipe = root.with_suffix(".yaml")
    destination = root / "retained.jsonl"
    recipe.write_text(
        json.dumps(
            {
                "project_name": "recipe-cache-reuse",
                "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
                "load_dataset_kwargs": {"num_proc": 1},
                "work_dir": root.as_posix(),
                "job_id": name,
                "export_path": destination.as_posix(),
                "np": 2,
                "auto_op_parallelism": False,
                "use_cache": True,
                "cache_compress": None,
                "op_fusion": False,
                "open_tracer": False,
                "process": RECIPE,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    reader_cache = run_dir / "reader-cache"
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (*overlay, checkout))),
        "HF_DATASETS_CACHE": str(reader_cache),
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
    }
    previous = set(reader_cache.rglob("cache-*.arrow"))
    log = root / "cli.log"
    with log.open("wb") as stream:
        start = perf_counter()
        completed = subprocess.run(
            [sys.executable, "tools/process_data.py", "--config", str(recipe)],
            cwd=checkout,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        seconds = perf_counter() - start
    if completed.returncode:
        raise RuntimeError(f"{root} exited {completed.returncode}. See {log}.")
    current = set(reader_cache.rglob("cache-*.arrow"))
    new_cache = sorted(current - previous)
    return {
        "seconds": seconds,
        "new_cache_files": sorted(path.name for path in new_cache),
        "new_cache_bytes": sum(path.stat().st_size for path in new_cache),
        "retained": file_identity(destination),
        "stats": file_identity(destination.with_name("retained_stats.jsonl")),
    }


def bench(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source = args.input.resolve(strict=True)
    checkouts = {"main": args.baseline.resolve(strict=True)}
    if args.candidate is not None:
        checkouts["candidate"] = args.candidate.resolve(strict=True)
    revisions = {
        key: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        for key, repo in checkouts.items()
    }
    runs = {name: [] for name in checkouts}
    expected = None
    for pair in range(1, args.pairs + 1):
        for name in list(checkouts) if pair % 2 else reversed(checkouts):
            run_dir = directory / f"{name}-{pair}"
            run_dir.mkdir()
            profiles = {}
            for job in ("cold-job", "warm-job"):
                profile = run_job(checkouts[name], source, run_dir, job, args.extra_pythonpath)
                identity = (profile["retained"], profile["stats"])
                if expected is None:
                    expected = identity
                assert identity == expected, (name, pair, job, identity, expected)
                profiles[job] = profile
                print(name, pair, job, json.dumps(profile), flush=True)
            runs[name].append(profiles)
    report = {
        "revisions": revisions,
        "input_rows": pq.read_metadata(source).num_rows,
        "input_sha256": file_identity(source)["sha256"],
        "cpu_workers": 2,
        "runs": runs,
        "median_seconds": {
            name: {job: median(row[job]["seconds"] for row in profiles) for job in ("cold-job", "warm-job")}
            for name, profiles in runs.items()
        },
    }
    (directory / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    bench(args)
