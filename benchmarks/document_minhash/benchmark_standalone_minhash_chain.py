"""Run two standalone MinHash passes and measure their combined memory footprint."""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest

OPERATORS = ("document_minhash_deduplicator", "document_minhash_deduplicator_with_uid")
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


def prepare(input_path, output_path, rows):
    with pq.ParquetFile(input_path) as parquet:
        source = pa.Table.from_batches([next(parquet.iter_batches(batch_size=rows))])
    if source.num_rows != rows:
        raise ValueError(f"Expected {rows} source records, got {source.num_rows}")
    second_field = [row.rsplit("\n", 1)[-1] for row in source["text"].to_pylist()]
    source = source.append_column("answer_text", pa.array(second_field))
    # Later rows have larger UIDs so the older representative takes precedence.
    source = source.append_column("__dj__uid", pa.array(range(1 << 50, (1 << 50) + rows)))
    pq.write_table(source, output_path, row_group_size=4096)


def memory_sample(process):
    rss = private = 0
    for member in [process, *process.children(recursive=True)]:
        try:
            info = member.memory_info()
        except psutil.NoSuchProcess:
            continue
        rss += info.rss
        # Windows private committed memory complements the working set.
        private += getattr(info, "private", 0)
    return rss / 2**20, private / 2**20


def run(checkout, source, job, workers, rows):
    job.mkdir()
    recipe = job / "recipe.json"
    retained = job / "retained.jsonl"
    parameters = dict(tokenization="character", window_size=10, num_permutations=128, jaccard_threshold=0.7)
    recipe.write_text(
        json.dumps(
            {
                "project_name": "minhash-chain",
                "dataset": {"configs": [{"type": "local", "path": str(source)}]},
                "load_dataset_kwargs": {"num_proc": 1},
                "export_path": str(retained),
                "work_dir": str(job),
                "job_id": job.name,
                "np": workers,
                "auto_op_parallelism": False,
                "use_cache": False,
                "cache_compress": None,
                "open_tracer": True,
                "trace_num": 16,
                "process": [
                    {OPERATORS[0]: {**parameters, "text_key": "text"}},
                    {OPERATORS[1]: {**parameters, "text_key": "answer_text"}},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "PYTHONPATH": str(checkout),
        "HF_DATASETS_CACHE": str(job.parent / "reader-cache"),
    }
    samples = []
    cli_log = job / "cli.log"
    with cli_log.open("wb") as log:
        started = perf_counter()
        child = subprocess.Popen(
            [sys.executable, "tools/process_data.py", "--config", str(recipe)],
            cwd=checkout,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        sampler = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                samples.append((datetime.now(), *memory_sample(sampler)))
            except (OSError, psutil.NoSuchProcess):
                pass
            sleep(0.05)
        seconds = perf_counter() - started
        if child.returncode:
            raise RuntimeError(f"{job.name} exited {child.returncode}. See {cli_log}.")
    log_lines = cli_log.read_text(encoding="utf-8", errors="replace").splitlines()

    def timestamps(marker):
        return [datetime.strptime(line[:23], TIMESTAMP_FORMAT) for line in log_lines if marker in line]

    starts = timestamps("Start clustering for")
    clustered = timestamps("clusters that includes multiple near-duplicate samples.")
    keeps = timestamps("samples after MinHash dedup.")
    if not len(starts) == len(clustered) == len(keeps) == len(OPERATORS):
        raise ValueError(f"Expected both MinHash passes in {cli_log}")

    def peaks(points):
        return {
            "peak_rss_mib": max(rss for _, rss, _ in points),
            "peak_private_mib": max(private for _, _, private in points),
        }

    second_map = peaks([point for point in samples if keeps[0] <= point[0] < starts[1]])
    second_scan = peaks([point for point in samples if starts[1] <= point[0] < clustered[1]])
    return {
        "seconds": seconds,
        "rows_per_second": rows / seconds,
        **peaks(samples),
        "rss_after_first_pass_before_second_clustering_mib": second_map["peak_rss_mib"],
        "private_after_first_pass_before_second_clustering_mib": second_map["peak_private_mib"],
        "rss_during_second_clustering_mib": second_scan["peak_rss_mib"],
        "private_during_second_clustering_mib": second_scan["peak_private_mib"],
        "collision_seconds_per_pass": [(end - start).total_seconds() for start, end in zip(starts, clustered)],
        "reported_clusters_per_pass": [
            int(match[1]) for line in log_lines if (match := re.search(r"There are (\d+) clusters that includes", line))
        ],
        "retained": digest(retained),
        "trace": {operator: digest(job / f"trace/duplicate-{operator}.jsonl") for operator in OPERATORS},
    }


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    prepare(args.source, source, args.rows)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "input_sha256": digest(source)["sha256"],
        "source_sha256": digest(args.source)["sha256"],
        "rows": args.rows,
        "workers": args.workers,
        "trace_budget_per_operator": 16,
        "revisions": {
            label: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for label, checkout in checkouts.items()
        },
        "runs": {label: [] for label in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            result = run(checkouts[arm], source, args.output / f"pair-{pair}-{arm}", args.workers, args.rows)
            outputs = result["retained"], result["trace"]
            if expected is None:
                expected = outputs
            if expected != outputs:
                raise ValueError(f"Export mismatch in pair {pair}, {arm}")
            report["runs"][arm].append(result)
            (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(pair, arm, json.dumps(result), flush=True)
    report["medians"] = {
        arm: {
            key: median(run[key] for run in runs) for key, value in runs[0].items() if isinstance(value, (int, float))
        }
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("medians", report["medians"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "output", "before", "after"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    settings = parser.parse_args()
    if min(settings.rows, settings.workers, settings.pairs) < 1:
        parser.error("Row, worker, and pair counts must be positive")
    main(settings)
