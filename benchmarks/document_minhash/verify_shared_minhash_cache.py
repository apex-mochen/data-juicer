"""Check same-key cold-cache contention and warm-cache reuse in the default CLI."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
from benchmark_exact_document import cache_manifest
from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark

OPERATOR = "document_minhash_deduplicator"
SIGNATURE = "__dj__minhash"


def signature_shards(directory):
    shards = {}
    for name, metadata in cache_manifest(directory).items():
        with pa.memory_map(str(directory / name), "r") as handle:
            columns = pa.ipc.open_stream(handle).schema.names
        if SIGNATURE in columns:
            shards[name] = {**metadata, "columns": columns}
    return shards


def git_head(checkout):
    return subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    revisions = {"candidate": git_head(args.checkout)}
    if args.previous:
        revisions["previous"] = git_head(args.previous)
    workloads = {}
    for name, payload_bytes in (("narrow", 0), ("wide", args.payload_bytes)):
        output = args.output / name
        output.mkdir()
        source = output / "input.parquet"
        rows = input_for_benchmark(args.source, source, args.documents, 2, False, payload_bytes, "separated")

        def run_job(label, cache, checkout=args.checkout):
            job = output / label
            try:
                result = run(
                    checkout,
                    source,
                    job,
                    args.workers,
                    rows,
                    [],
                    use_cache=True,
                    cache_directory=cache,
                    trace_num=319,
                )
            except RuntimeError:
                log = (job / "cli.log").read_text(encoding="utf-8", errors="replace")
                if "WinError 1224" not in log or "shutil.move(tmp_file.name, cache_file_name)" not in log:
                    raise
                return {
                    "status": "cache_publication_failed",
                    "windows_error_codes": [code for code in (183, 1224) if f"WinError {code}" in log],
                }
            return {"status": "ok", **result}

        upgrade_cache = output / "upgrade-cache"
        first = run_job("seed", upgrade_cache, args.previous or args.checkout)
        seed_shards = signature_shards(upgrade_cache)
        followup = run_job("warm", upgrade_cache)
        if first["status"] != "ok" or followup["status"] != "ok":
            raise ValueError(f"Serial jobs failed in {name}")
        if (first["retained"], first["trace"]) != (followup["retained"], followup["trace"]):
            raise ValueError(f"Serial outputs differ in {name}")
        if len(seed_shards) != args.workers or seed_shards != signature_shards(upgrade_cache):
            raise ValueError(f"Warm session did not reuse the original {name} shards")
        expected_projection = payload_bytes > 0
        if any((shard["columns"] == [SIGNATURE]) != expected_projection for shard in seed_shards.values()):
            raise ValueError(f"Unexpected hash columns in {name} fixture")

        pairs = []
        for number in range(args.pairs):
            cache = output / f"pair-{number}-cold-cache"
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda side: run_job(f"pair-{number}-{side}", cache), ("left", "right")))
            shards = signature_shards(cache)
            for result in results:
                if result["status"] == "ok" and (result["retained"], result["trace"]) != (
                    first["retained"],
                    first["trace"],
                ):
                    raise ValueError(f"Concurrent output differed in {name}, pair {number}")
            if all(result["status"] == "ok" for result in results) and (
                len(shards) != args.workers
                or any((shard["columns"] == [SIGNATURE]) != expected_projection for shard in shards.values())
            ):
                raise ValueError(f"Unexpected shared shards in {name}, pair {number}")
            pairs.append({"jobs": results, "signature_shards": shards})
            print(name, number, [result["status"] for result in results], flush=True)
        workloads[name] = {
            "input_sha256": digest(source)["sha256"],
            "input_rows": rows,
            "payload_bytes": payload_bytes,
            "seed": first,
            "warm": followup,
            "seed_signature_shards": seed_shards,
            "pairs": pairs,
        }
    report = {
        "source_sha256": digest(args.source)["sha256"],
        "workers": args.workers,
        "trace_budget": 319,
        "revisions": revisions,
        "workloads": workloads,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    failures = sum(
        job["status"] != "ok" for workload in workloads.values() for pair in workload["pairs"] for job in pair["jobs"]
    )
    print(f"{failures} publication failures across {2 * len(workloads) * args.pairs} concurrent jobs", flush=True)
    if failures and not args.record_race:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "previous", "source", "output"):
        parser.add_argument(f"--{name}", required=name != "previous", type=lambda value: Path(value).resolve())
    parser.add_argument("--documents", type=int, default=4096)
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--record-race", action="store_true")
    options = parser.parse_args()
    if min(options.documents, options.payload_bytes, options.workers, options.pairs) < 1:
        parser.error("Use positive document, payload, worker, and pair counts")
    main(options)
