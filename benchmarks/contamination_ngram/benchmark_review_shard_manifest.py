"""Replay a signed score batch and verify contamination review against a shard manifest."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs, suite_options
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, measure_cli, sha256
from benchmark_review_cutoff import stage_copies
from benchmark_review_payload_projection import BUDGET, PAYLOAD_COLUMNS
from benchmark_shared_suite_index import RESERVATION, SUITES

REVIEW = (sys.executable, "-m", "tools.postprocess.contamination_review")


def review_command(output, args):
    command = [
        *REVIEW,
        *args,
        "--output",
        str(output),
        "--threshold",
        str(THRESHOLD),
        "--budget",
        str(BUDGET),
        "--require-score-provenance",
        "--unique-id-key",
        "id",
    ]
    for suite, seats in RESERVATION.items():
        command.extend(("--reserve-suite", suite, str(seats)))
    for column in PAYLOAD_COLUMNS:
        command.extend(("--payload-column", column))
    return command


def compare(checkout, folder, paths, repeats, expected):
    folder.mkdir()
    env = {**os.environ, "PYTHONPATH": str(checkout)}
    manifest = folder / "scored-run.json"
    direct = ["--shards", *map(str, paths)]
    pinned = ["--shard-manifest", str(manifest)]
    creation = measure_cli(
        [*REVIEW, *direct, "--write-shard-manifest", str(manifest)], checkout, env, folder / "manifest.log"
    )
    trials = {"direct": [], "manifest": []}
    for repeat in range(repeats):
        modes = tuple(trials) if repeat % 2 == 0 else tuple(reversed(trials))
        for mode in modes:
            tag = f"{repeat}-{mode}"
            queue = folder / f"{tag}.parquet"
            metrics = measure_cli(
                review_command(queue, direct if mode == "direct" else pinned), checkout, env, folder / f"{tag}.log"
            )
            table = pq.read_table(queue)
            if expected is None:
                expected = table
            assert table.num_rows == BUDGET and table.equals(expected)
            trials[mode].append(metrics)
        print(f"{len(paths)} shards, pair {repeat + 1} reproduced {BUDGET} ordered records", flush=True)
    return {
        "rows": sum(pq.read_metadata(path).num_rows for path in paths),
        "shards": len(paths),
        "input_bytes": sum(path.stat().st_size for path in paths),
        "identical_ordered_queues": True,
        "manifest_creation": creation,
        "medians_seconds": {name: median(run["seconds"] for run in runs) for name, runs in trials.items()},
        "trials": trials,
    }, expected


def verify_interrupted_jobs(checkout, folder, shards):
    manifest = folder / "scored-run.json"
    queue = folder / "0-manifest.parquet"
    previous = sha256(queue)
    lost_file = folder / "incomplete-review.parquet"
    environment = {**os.environ, "PYTHONPATH": str(checkout)}
    measure_cli(
        review_command(lost_file, ["--shards", *map(str, shards[:-1])]), checkout, environment, folder / "lost.log"
    )
    partial = pq.read_table(lost_file)
    complete = pq.read_table(queue)
    assert len(partial) == BUDGET and not partial.equals(complete)
    omitted = len(set(complete["id"].to_pylist()).difference(partial["id"].to_pylist()))
    probe = review_command(queue, ["--shard-manifest", str(manifest)])
    shard = shards[-1]
    saved = shard.with_suffix(".saved")
    shard.replace(saved)
    try:
        missing = subprocess.run(probe, cwd=checkout, env=environment, capture_output=True, text=True)
        assert missing.returncode == 2 and shard.name in missing.stderr
        assert sha256(queue) == previous

        original = pq.read_table(saved)
        position = original.schema.get_field_index("text")
        text = original["text"].to_pylist()
        text[0] += " [replacement export]"
        replacement = original.set_column(position, original.schema.field(position), pa.array(text))
        pq.write_table(replacement, shard)
        assert pq.read_metadata(shard).num_rows == len(original)
        changed = subprocess.run(probe, cwd=checkout, env=environment, capture_output=True, text=True)
        assert changed.returncode == 2 and "SHA-256" in changed.stderr
        assert sha256(queue) == previous
    finally:
        saved.replace(shard)
    return {
        "partial_direct_review_rows": len(partial),
        "partial_direct_review_same_as_complete": False,
        "complete_queue_ids_omitted_from_partial_review": omitted,
        "missing_manifest_shard_exit_code": missing.returncode,
        "changed_same_row_count_exit_code": changed.returncode,
        "preserved_review_sha256": previous,
    }


def benchmark(args):
    args.output.mkdir(parents=True)
    query = sorted(args.prepared_run.glob("input-*.parquet"))
    if len(query) != 4:
        raise ValueError("expected four prepared inputs")
    refs = {name: args.prepared_run / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    cache = args.output / "index-cache"
    shutil.copytree(args.warm_cache, cache, ignore=shutil.ignore_patterns("*.lock"))
    jobs = [(f"score-{i:02d}", path, next(iter(refs.values()))) for i, path in enumerate(query)]
    scoring = args.output / "jobs"
    options = {**suite_options(refs), "stats_export_columns": list(PAYLOAD_COLUMNS)}
    seconds, peak, outcomes = score_jobs(args.checkout, scoring, jobs, 2, cache, options, hash_outputs=False)
    shards = [scoring / tag / "scored.parquet" for tag, _, _ in jobs]
    native, queue = compare(args.checkout, args.output / "native", shards, args.repeats, None)
    retained = sum(len(ids) for _, ids in outcomes)
    assert native["rows"] == 35189 and retained == 8701
    scaled = stage_copies(shards, args.output / "retried-shards", args.copies)
    repeated, _ = compare(args.checkout, args.output / "repeated", scaled, args.repeats, queue)
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip(),
        "dependencies": cli_dependencies(args.checkout, []),
        "input_sha256": [sha256(path) for path in query],
        "reference_sha256": {name: sha256(path) for name, path in refs.items()},
        "scored_shard_sha256": [sha256(path) for path in shards],
        "scoring": {"seconds": seconds, "peak_process_tree_rss_mib": peak, "retained_rows": retained},
        "budget": BUDGET,
        "reservations": RESERVATION,
        "native": native,
        "repeated": repeated,
        "faults": verify_interrupted_jobs(args.checkout, args.output / "native", shards),
    }
    (args.output / "review-shard-manifest-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkout", "prepared-run", "warm-cache", "output"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    settings = parser.parse_args()
    if settings.copies < 1 or settings.repeats < 1:
        parser.error("use positive copy and replay counts")
    benchmark(settings)
