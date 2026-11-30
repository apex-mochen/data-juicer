"""Measure MinHash signature reuse when consecutive CLI jobs change worker count."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copytree, ignore_patterns

from benchmark_multilingual import digest, run
from benchmark_standalone_minhash_trace import input_for_benchmark
from verify_shared_minhash_cache import OPERATOR, git_head, signature_shards


def outputs(result):
    return result["retained"], result["trace"]


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    source = args.output / "input.parquet"
    rows = input_for_benchmark(args.source, source, args.rows, 1, False, args.payload_bytes, "source")

    def run_job(checkout, job, workers, cache):
        result = run(checkout, source, job, workers, rows, [], use_cache=True, cache_directory=cache, trace_num=319)
        result["workers"] = workers
        print(job.parent.name, job.name, workers, f"{result['seconds']:.3f}", flush=True)
        return result

    checkouts = {"before": args.before, "after": args.after}
    report = {
        "revisions": {arm: git_head(checkout) for arm, checkout in checkouts.items()},
        "operator": OPERATOR,
        "input_rows": rows,
        "source_sha256": digest(args.source)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "payload_bytes_per_row": args.payload_bytes,
        "trace_budget": 319,
        "runs": {arm: [] for arm in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            directory = args.output / f"pair-{pair}-{arm}"
            cache = directory / "cache"
            directory.mkdir()
            sessions = []
            for index, workers in enumerate((2, 1, 4, 2)):
                result = run_job(checkouts[arm], directory / f"job-{index}", workers, cache)
                if expected is None:
                    expected = outputs(result)
                if outputs(result) != expected:
                    raise ValueError(f"Output mismatch in {directory.name}, job {index}")
                sessions.append({"result": result, "signature_shards": signature_shards(cache)})
            if len(sessions[0]["signature_shards"]) != 2:
                raise ValueError(f"Expected two seed shards in {directory.name}")
            if arm == "after" and any(
                session["signature_shards"] != sessions[0]["signature_shards"] for session in sessions
            ):
                raise ValueError(f"Signature cache files changed in {directory.name}")
            report["runs"][arm].append(sessions)
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.check_recovery:
        seed_dir = args.output / "pair-0-after" / "cache"
        recovery = args.output / "recovery"
        recovery.mkdir()
        cache = recovery / "cache"
        seed = signature_shards(seed_dir)
        missing = sorted(seed)[-1]
        # Start from one complete published shard, as after an interrupted job.
        copytree(seed_dir, cache, ignore=ignore_patterns(Path(missing).name))
        previous = signature_shards(cache)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = list(
                pool.map(lambda workers: run_job(args.after, recovery / f"job-{workers}", workers, cache), (1, 4))
            )
        repaired = signature_shards(cache)
        if (
            any(outputs(job) != expected for job in jobs)
            or set(repaired) != set(seed)
            or any(repaired[path] != metadata for path, metadata in previous.items())
            or digest(seed_dir / missing) != digest(cache / missing)
        ):
            raise ValueError("Recovery changed a valid shard, failed to restore the missing shard or changed exports")
        report["recovery"] = {
            "missing_shard": missing,
            "signature_shards_before": previous,
            "signature_shards_after": repaired,
            "restored_shard_sha256": digest(cache / missing)["sha256"],
            "jobs": jobs,
        }

        legacy_cache = args.output / "pair-0-before" / "cache"
        migration_before = signature_shards(legacy_cache)
        legacy_one_worker = {name for name in migration_before if "_of_" not in Path(name).name}
        if len(legacy_one_worker) != 1 or not any(
            Path(name).stem.split("_")[0] == Path(next(iter(legacy_one_worker))).stem for name in seed
        ):
            raise ValueError("Candidate seed key differs from the original one-worker key")
        migration = run_job(args.after, args.output / "reuse-existing-one-worker", 4, legacy_cache)
        if outputs(migration) != expected or signature_shards(legacy_cache) != migration_before:
            raise ValueError("Candidate did not reuse the existing one-worker cache")
        report["reuse_existing_one_worker"] = {"result": migration, "signature_shards": migration_before}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--rows", type=int, default=49152)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--payload-bytes", type=int, default=0)
    parser.add_argument("--check-recovery", action="store_true")
    options = parser.parse_args()
    if options.rows < 4 or options.pairs < 1 or options.payload_bytes < 0:
        parser.error("Use at least four rows, a positive pair count, and nonnegative payload bytes")
    main(options)
