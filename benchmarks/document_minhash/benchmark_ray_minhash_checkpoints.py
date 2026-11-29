"""Compare two automatic-UID MinHash stages in one public Ray recipe."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest
from benchmark_ray_bts_recipe import checksum, document_lines


class RayStartupError(Exception):
    pass


def make_input(path, count):
    originals = []
    input_rows = []
    for index in range(count):
        text = hashlib.shake_256(str(index).encode("ascii")).hexdigest(48)
        record = {"id": index, "text": text[:48] + " " + text[48:]}
        originals.append(record)
        raw = {"id": index, "text": "\t" + text[:48] + "\t" + text[48:] + "\n"}
        input_rows.extend([raw] * 4)
    pq.write_table(pa.Table.from_pylist(input_rows), path, row_group_size=1024)
    return sorted(document_lines(originals))


def run(args, checkout, job, input_path, expected):
    job.mkdir()
    output = job / "retained.parquet"
    recipe = job / "recipe.yaml"
    operator = {
        "ray_bts_minhash_deduplicator": {
            "tokenization": "character",
            "window_size": 6,
            "num_permutations": 32,
            "num_bands": 8,
            "num_rows_per_band": 4,
            "union_find_parallel_num": 2,
        }
    }
    config = {
        "project_name": "minhash-checkpoint-isolation",
        "dataset": {"configs": [{"type": "local", "path": input_path.as_posix()}]},
        "export_path": output.as_posix(),
        "export_type": "parquet",
        "executor_type": "ray",
        "ray_address": "auto",
        "work_dir": (job / "work").as_posix(),
        "job_id": job.name,
        "override_num_blocks": 12,
        "open_tracer": False,
        "auto_op_parallelism": False,
        "process": [operator, {"whitespace_normalization_mapper": {}}, operator],
    }
    recipe.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = os.environ | {"PYTHONPATH": str(checkout), "RAY_TMPDIR": str(job), "RAY_DEDUP_LOGS": "0", "PYTHONUTF8": "1"}
    runner = Path(__file__).with_name("benchmark_ray_bts_recipe.py")
    log = job / "recipe.log"
    with log.open("wb") as stream:
        start = perf_counter()
        child = subprocess.run(
            [sys.executable, str(runner), "--worker", str(recipe), "--object-store-mib", str(args.object_store_mib)],
            env=env,
            cwd=checkout,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        seconds = perf_counter() - start
    messages = log.read_text(encoding="utf-8", errors="replace")
    if child.returncode:
        if "Failed to register worker to Raylet" in messages and "MinHash time = " not in messages:
            raise RayStartupError(f"Raylet rejected local worker registration. See {log}.")
        raise RuntimeError(f"Ray recipe exited with status {child.returncode}. See {log}.")
    records = pq.read_table(output).to_pylist()
    lines = sorted(document_lines(records))
    hash_times = [float(value) for value in re.findall(r"MinHash time = ([\d.]+)", messages)]
    if len(hash_times) != 2:
        raise RuntimeError(f"Expected two MinHash stages. See {log}.")
    temp_parent = job / "work" / job.name / ".tmp"
    if list(temp_parent.glob("**/*.parquet")):
        raise RuntimeError(f"The executor left MinHash checkpoint files behind. See {log}.")
    return {
        "seconds": seconds,
        "minhash_seconds": hash_times,
        "retained_rows": len(records),
        "unnormalized_rows": sum("\t" in row["text"] for row in records),
        "retained_multiset_sha256": checksum(lines),
        "matches_full_record_oracle": lines == expected,
    }


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    expected = make_input(source, args.documents)
    arms = {"before": args.before, "after": args.after}
    report = {
        "input_rows": args.documents * 4,
        "input_sha256": digest(source)["sha256"],
        "expected_records": len(expected),
        "expected_multiset_sha256": checksum(expected),
        "object_store_mib": args.object_store_mib,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in arms.items()
        },
        "runs": {arm: [] for arm in arms},
        "ray_startup_retries": [],
    }
    for pair in range(args.pairs):
        for arm in arms if pair % 2 == 0 else reversed(arms):
            job = args.output / f"{pair}-{arm}"
            try:
                result = run(args, arms[arm], job, source, expected)
            except RayStartupError as error:
                print(error, file=sys.stderr, flush=True)
                report["ray_startup_retries"].append(job.name)
                result = run(args, arms[arm], job.with_name(f"{job.name}-retry"), source, expected)
            print(pair, arm, json.dumps(result), flush=True)
            if arm == "after" and not result["matches_full_record_oracle"]:
                raise RuntimeError(f"Complete records differ from the oracle in pair {pair}")
            report["runs"][arm].append(result)
    report["median_seconds"] = {arm: median(run["seconds"] for run in runs) for arm, runs in report["runs"].items()}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda item: Path(item).resolve(), required=True)
    parser.add_argument("--documents", type=int, default=4096)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--object-store-mib", type=int, default=256)
    options = parser.parse_args()
    if min(options.documents, options.pairs, options.object_store_mib) < 1:
        parser.error("numeric arguments must be positive")
    main(options)
