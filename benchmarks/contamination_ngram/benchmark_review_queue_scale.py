"""Measure local scored-shard queue building at the original and replayed scale."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from benchmark_ngram_cli import THRESHOLD, cli_dependencies, measure_cli, sha256
from benchmark_review_queue_cli import FULL_SORT


def replay_shards(template, output, copies):
    output.mkdir()
    shards = []
    for copy in range(copies):
        for i, source in enumerate(template):
            target = output / f"copy-{copy:02d}-part-{i:02d}.parquet"
            shutil.copyfile(source, target)
            shards.append(target)
    return shards


def measure_scenario(name, shards, args, output, checkouts, overlay):
    runs = {mode: [] for mode in checkouts}
    rows = sum(pq.read_metadata(path).num_rows for path in shards)
    expected = None
    for repeat in range(args.repeats):
        modes = list(runs)
        rotation = repeat % len(modes)
        for mode in modes[rotation:] + modes[:rotation]:
            checkout = checkouts[mode]
            job = output / f"{name}-{mode}-{repeat}"
            job.mkdir()
            destination = job / "review.parquet"
            inputs = [str(shard) for shard in shards]
            if mode == "full_sort":
                command = [sys.executable, "-c", FULL_SORT, str(destination), str(args.budget), str(THRESHOLD), *inputs]
            else:
                command = [
                    sys.executable,
                    "tools/postprocess/contamination_review.py",
                    "--output",
                    str(destination),
                    "--budget",
                    str(args.budget),
                    "--threshold",
                    str(THRESHOLD),
                    "--shards",
                    *inputs,
                ]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout])}
            sample = measure_cli(command, checkout, env, job / "cli.log")
            queue = pq.read_table(destination)
            assert len(queue) == args.budget
            if mode == "full_sort" and expected is None:
                expected = queue
            assert queue.equals(expected), job.name
            sample["queue_sha256"] = sha256(destination)
            runs[mode].append(sample)
            print(f"{job.name}: {sample['seconds']:.3f} s, {sample['peak_process_tree_rss_mib']:.1f} MiB", flush=True)

    summary = {}
    for mode, samples in runs.items():
        seconds = median(sample["seconds"] for sample in samples)
        summary[mode] = {
            "median_seconds": seconds,
            "rows_per_second": rows / seconds,
            "max_rss_mib": max(sample["peak_process_tree_rss_mib"] for sample in samples),
        }
    return {
        "rows": rows,
        "shards": len(shards),
        "input_bytes": sum(shard.stat().st_size for shard in shards),
        "trials": runs,
        "summary": summary,
    }


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    template = sorted(args.scored_run.resolve().glob("score-*/scored.parquet"))
    original_report = json.loads((args.scored_run / "review-queue-results.json").read_text(encoding="utf-8"))
    for path, expected in zip(template, original_report["scored_shards"], strict=True):
        assert sha256(path) == expected["scored_sha256"]
    copies = replay_shards(template, output / "replayed-shards", args.copies)
    before, after = args.before.resolve(), args.after.resolve()
    checkouts = {"full_sort": after, "row_heap": before, "batch_shortlist": after}
    overlay = [path.resolve() for path in args.pythonpath]
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "budget": args.budget,
        "copies": args.copies,
        "revisions": {
            mode: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for mode, checkout in checkouts.items()
        },
        "dependencies": cli_dependencies(after, overlay),
        "original": measure_scenario("original", template, args, output, checkouts, overlay),
        "replay": measure_scenario("replay", copies, args, output, checkouts, overlay),
    }
    (output / "scale-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "scored-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=5)
    benchmark(parser.parse_args())
