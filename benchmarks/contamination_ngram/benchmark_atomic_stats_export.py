"""Inject a failed scoring-shard write and replay the signed review through retry."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs, suite_options
from benchmark_ngram_cli import OP, cli_dependencies, measure_cli, sha256
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_review_shard_manifest import REVIEW, review_command
from benchmark_shared_suite_index import RESERVATION, SUITES

WRITE_FAILURE = "injected failure after writing one Parquet row"
FAULT_DRIVER = """
import runpy
from pathlib import Path

from data_juicer.core.exporter import Exporter

if __name__ == "__main__":
    original = Exporter.to_parquet

    def interrupted_export(dataset, path, **kwargs):
        if Path(path).name == "scored.parquet":
            original(dataset.select([0]), path, **kwargs)
            raise OSError("injected failure after writing one Parquet row")
        original(dataset, path, **kwargs)

    Exporter.to_parquet = staticmethod(interrupted_export)
    runpy.run_path("tools/process_data.py", run_name="__main__")
"""


def run_command(command, checkout, environment, log):
    start = perf_counter()
    with log.open("wb") as stream:
        process = subprocess.run(command, cwd=checkout, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    return {"exit_code": process.returncode, "seconds": perf_counter() - start}


def verify_export(checkout, directory, source_shards, recipe, driver, *, atomic):
    directory.mkdir()
    shards = [directory / source.parent.name / source.name for source in source_shards]
    for source, destination in zip(source_shards, shards, strict=True):
        destination.parent.mkdir()
        shutil.copyfile(source, destination)

    environment = {
        **os.environ,
        "PYTHONPATH": str(checkout),
        "HF_DATASETS_CACHE": str(directory / "reader-cache"),
    }
    manifest = directory / "scores.json"
    output = directory / "review.parquet"
    finalize = [*REVIEW, "--shards", *map(str, shards), "--write-shard-manifest", str(manifest)]
    measure_cli(finalize, checkout, environment, directory / "manifest.log")
    review = review_command(output, ["--shard-manifest", str(manifest)])
    measure_cli(review, checkout, environment, directory / "original-review.log")
    original_queue = pq.read_table(output)
    original_queue_sha256 = sha256(output)
    original_shard_sha256 = sha256(shards[0])

    config = json.loads(recipe.read_text(encoding="utf-8"))
    config.update(work_dir=(directory / "retry").as_posix(), export_path=(directory / "retained.parquet").as_posix())
    config["process"][0][OP]["stats_export_path"] = shards[0].as_posix()
    retry = directory / "retry.yaml"
    retry.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    fault_log = directory / "write-failure.log"
    fault = run_command([sys.executable, str(driver), "--config", str(retry)], checkout, environment, fault_log)
    assert fault["exit_code"] != 0 and WRITE_FAILURE in fault_log.read_text(encoding="utf-8", errors="replace")
    prior_shard_preserved = sha256(shards[0]) == original_shard_sha256
    failed_rows = pq.read_metadata(shards[0]).num_rows
    assert prior_shard_preserved is atomic
    assert failed_rows == (pq.read_metadata(source_shards[0]).num_rows if atomic else 1)
    assert not list(shards[0].parent.glob(".dj-stats-*"))

    after_fault = run_command(review, checkout, environment, directory / "review-after-failure.log")
    assert after_fault["exit_code"] == (0 if atomic else 2)
    assert sha256(output) == original_queue_sha256

    success = measure_cli(
        [sys.executable, "tools/process_data.py", "--config", str(retry)],
        checkout,
        environment,
        directory / "retry.log",
    )
    assert all(
        pq.read_table(left).equals(pq.read_table(right)) for left, right in zip(shards, source_shards, strict=True)
    )
    same_snapshot_bytes = sha256(shards[0]) == original_shard_sha256
    if not same_snapshot_bytes:
        measure_cli(finalize, checkout, environment, directory / "retry-manifest.log")
    recovered = measure_cli(review, checkout, environment, directory / "review-after-retry.log")
    assert pq.read_table(output).equals(original_queue)
    result = {
        "write_failure": fault,
        "old_shard_preserved_byte_for_byte": prior_shard_preserved,
        "shard_rows_after_write_failure": failed_rows,
        "review_after_write_failure": after_fault,
        "previous_queue_preserved_byte_for_byte": True,
        "successful_retry": success,
        "original_manifest_matches_retry": same_snapshot_bytes,
        "review_after_retry": recovered,
        "retry_scores_and_review_match": True,
        "review_sha256": original_queue_sha256,
    }
    print(
        f"{directory.name}: {failed_rows} scored rows after failure, review exit {after_fault['exit_code']}", flush=True
    )
    return result, original_queue


def benchmark(args):
    args.output.mkdir(parents=True)
    query = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(query) != 4:
        raise ValueError("expected four prepared inputs")
    refs = {name: args.prepared_run / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    cache = args.output / "index-cache"
    shutil.copytree(args.warm_cache, cache, ignore=shutil.ignore_patterns("*.lock"))
    jobs = [(f"score-{i:02d}", path, next(iter(refs.values()))) for i, path in enumerate(query)]
    initial = args.output / "initial"
    options = {**suite_options(refs), "stats_export_columns": list(PAYLOAD_COLUMNS)}
    seconds, peak, outcomes = score_jobs(args.before, initial, jobs, 2, cache, options, hash_outputs=False)
    shards = [initial / tag / "scored.parquet" for tag, _, _ in jobs]
    rows = sum(pq.read_metadata(path).num_rows for path in shards)
    retained = sum(len(ids) for _, ids in outcomes)
    assert (rows, retained) == (35189, 8701)
    driver = args.output / "inject-export-failure.py"
    driver.write_text(FAULT_DRIVER, encoding="utf-8")
    recipe = shards[0].with_name("recipe.yaml")

    before, base_queue = verify_export(args.before, args.output / "baseline", shards, recipe, driver, atomic=False)
    after, queue = verify_export(args.after, args.output / "atomic", shards, recipe, driver, atomic=True)
    assert len(queue) == BUDGET and base_queue.equals(queue)
    report = {
        "revisions": {
            key: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for key, checkout in (("before", args.before), ("after", args.after))
        },
        "dependencies": cli_dependencies(args.after, []),
        "input_sha256": [sha256(path) for path in query],
        "reference_sha256": {name: sha256(path) for name, path in refs.items()},
        "scoring": {"seconds": seconds, "peak_process_tree_rss_mib": peak, "rows": rows, "retained_rows": retained},
        "retry_input_rows": pq.read_metadata(shards[0]).num_rows,
        "budget": BUDGET,
        "reservations": RESERVATION,
        "baseline": before,
        "atomic": after,
    }
    (args.output / "atomic-stats-export-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "warm-cache", "output"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    benchmark(parser.parse_args())
