"""Replay exact-to-MinHash workflows across checkouts, settings and shared caches."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_exact_document import cache_manifest, stage_times
from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark

EXACT = "document_deduplicator"
MINHASH = "document_minhash_deduplicator"
HASH_COLUMN = "__dj__hash"
MODES = {
    "literal": {},
    "normalized": {"lowercase": True, "ignore_non_character": True},
}
SENTINEL_PREFIX = "normalize-probe:"
SENTINEL_IDS = {
    "literal": [f"{SENTINEL_PREFIX}first", f"{SENTINEL_PREFIX}second"],
    "normalized": [f"{SENTINEL_PREFIX}first"],
}


def prepare(corpus, output, documents):
    fixture = output.parent / "base.parquet"
    input_for_benchmark(corpus, fixture, documents, 2, False, 256, "separated")
    table = pq.read_table(fixture)
    sentinels = pa.Table.from_pylist(
        [
            {
                "id": f"{SENTINEL_PREFIX}first",
                "domain": "fixture",
                "text": "CORE HASH CASE PROBE 1874!",
                "raw_metadata": "first",
            },
            {
                "id": f"{SENTINEL_PREFIX}second",
                "domain": "fixture",
                "text": "core hash case probe 3965?",
                "raw_metadata": "second",
            },
        ],
        schema=table.schema,
    )
    table = pa.concat_tables([table, sentinels])
    pq.write_table(table, output, row_group_size=4096)
    return len(table)


def projected_cache(cache, manifest):
    projected = {}
    for name, metadata in manifest.items():
        with pa.memory_map(str(cache / name), "r") as handle:
            schema = pa.ipc.open_stream(handle).schema
            if schema.names == [HASH_COLUMN]:
                projected[name] = metadata
    return projected


def git_head(checkout):
    return subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    rows = prepare(args.source, source, args.documents)
    os.environ["PYTHONHASHSEED"] = "0"
    shared_cache = args.output / "migration-cache"
    checkouts = {"main": args.before, "candidate": args.after, "combined": args.combined}
    revisions = {label: git_head(checkout) for label, checkout in checkouts.items()}

    def run_job(label, checkout, mode, cache):
        job = args.output / label
        result = run(
            checkouts[checkout],
            source,
            job,
            args.workers,
            rows,
            [],
            use_cache=True,
            trace_num=319,
            cache_directory=cache,
            read_stage_times=stage_times,
            pipeline=[
                {EXACT: MODES[mode]},
                {
                    MINHASH: {
                        "tokenization": "character",
                        "window_size": 10,
                        "num_permutations": 128,
                        "jaccard_threshold": 0.7,
                        "lowercase": False,
                    }
                },
            ],
        )
        with (job / "retained.jsonl").open(encoding="utf-8") as retained:
            sentinels = [row["id"] for line in retained if (row := json.loads(line))["id"].startswith(SENTINEL_PREFIX)]
        if sentinels != SENTINEL_IDS[mode]:
            raise ValueError(f"Settings {mode!r} retained unexpected sentinel rows in {label}: {sentinels}")
        return {"checkout": checkout, "mode": mode, "sentinels": sentinels, **result}

    runs = {}

    def serial(label, checkout, mode):
        result = run_job(label, checkout, mode, shared_cache)
        manifest = cache_manifest(shared_cache)
        result["cache"] = manifest
        result["projected_cache"] = projected_cache(shared_cache, manifest)
        runs[label] = result
        print(label, result["seconds"], result["retained"]["lines"], len(result["projected_cache"]), flush=True)
        return result

    for mode in MODES:
        serial(f"main-{mode}", "main", mode)
    legacy = runs["main-normalized"]["cache"]
    if not legacy or runs["main-normalized"]["projected_cache"]:
        raise ValueError("Expected a populated legacy cache without projected hash files")

    for mode in MODES:
        cold = serial(f"candidate-{mode}-cold", "candidate", mode)
        warm = serial(f"candidate-{mode}-warm", "candidate", mode)
        if cold["projected_cache"] != warm["projected_cache"]:
            raise ValueError(f"Candidate rewrote projected files for {mode}")
    literal = runs["candidate-literal-cold"]["projected_cache"]
    normalized = runs["candidate-normalized-cold"]["projected_cache"]
    if len(literal) != args.workers or len(normalized.keys() - literal.keys()) != args.workers:
        raise ValueError("The two normalization settings did not create disjoint projected hash shards")
    if any(normalized.get(key) != value for key, value in literal.items()):
        raise ValueError("Changing the mode rewrote literal-mode hash shards")

    replay = serial("candidate-literal-replay", "candidate", "literal")
    if replay["projected_cache"] != normalized:
        raise ValueError("Switching back rewrote projected hash shards")
    rollback = serial("main-literal-rollback", "main", "literal")
    if rollback["projected_cache"] != normalized or any(
        rollback["cache"].get(key) != value for key, value in legacy.items()
    ):
        raise ValueError("Legacy and projected shards did not coexist through rollback")

    for mode in MODES:
        serial(f"combined-{mode}", "combined", mode)

    concurrent_caches = {}
    for pair in range(args.concurrent_pairs):
        race_cache = args.output / f"concurrent-{pair}-cache"
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = {
                label: executor.submit(run_job, label, args.concurrent_checkout, "normalized", race_cache)
                for label in (f"concurrent-{pair}-first", f"concurrent-{pair}-second")
            }
            for label, future in pending.items():
                runs[label] = future.result()
                print(label, runs[label]["seconds"], runs[label]["retained"]["lines"], flush=True)
        race_projected = projected_cache(race_cache, cache_manifest(race_cache))
        if len(race_projected) != args.workers:
            raise ValueError(f"Concurrent pair {pair} produced an unexpected number of projected hash shards")
        concurrent_caches[race_cache.name] = race_projected

    for label, result in runs.items():
        reference = runs[f"main-{result['mode']}"]
        if (result["retained"], result["trace"]) != (reference["retained"], reference["trace"]):
            raise ValueError(f"Retained records or traces diverged in {label}")
        if not all(item["lines"] for item in result["trace"].values()):
            raise ValueError(f"One of the deduplication stages wrote no trace pairs in {label}")
    manifest = {
        "source_sha256": digest(args.source)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "input_rows": rows,
        "workers": args.workers,
        "hash_seed": 0,
        "trace_budget_per_operator": 319,
        "revisions": revisions,
        "runs": runs,
        "concurrent_projected_caches": concurrent_caches,
    }
    (args.output / "workflow.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "combined", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--documents", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--concurrent-pairs", type=int, default=3)
    parser.add_argument("--concurrent-checkout", choices=("candidate", "combined"), default="candidate")
    options = parser.parse_args()
    if min(options.documents, options.workers, options.concurrent_pairs) < 1:
        parser.error("Provide positive document, worker, and concurrent pair counts")
    main(options)
