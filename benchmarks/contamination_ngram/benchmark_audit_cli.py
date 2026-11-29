"""Verify bounded, ordered rejection traces in the regular Data-Juicer CLI."""

import argparse
import json
import platform
import subprocess
from math import isclose
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from benchmark_ngram_cli import OP, THRESHOLD, cli_dependencies, read_jsonl, run, sha256

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"


def reference_paths(directory):
    return directory / "input.parquet", directory / "reference.jsonl", directory / "shared-index"


def reproduce_failure(arguments, overlay, output):
    source, reference, cache = reference_paths(arguments.smoke_run.resolve())
    failures = []
    for workers in (1, 2):
        tag = f"baseline-trace-{workers}"
        try:
            run(arguments.before.resolve(), output, tag, source, reference, cache, overlay, workers, trace_num=10)
        except RuntimeError:
            log = output / tag / "cli.log"
            assert "AuthenticationError: digest sent was rejected" in log.read_text(encoding="utf-8", errors="replace")
            failures.append({"workers": workers, "error": "AuthenticationError: digest sent was rejected"})
        else:
            raise AssertionError(f"The previous revision unexpectedly completed with {workers} scoring workers")
    return failures


def expected_results(directory, source, budget):
    rows = pq.read_table(source, columns=["id", "domain", "text"]).to_pylist()
    audit = directory / "audit-before"
    all_rows = read_jsonl(audit / "retained.jsonl")
    assert [row["id"] for row in all_rows] == [row["id"] for row in rows]
    scores = read_jsonl(audit / "retained_stats.jsonl")
    rejected, kept = [], []
    for row, fields in zip(rows, scores, strict=True):
        stats = fields[STATS]
        if stats[RATIO] <= THRESHOLD:
            kept.append(row["id"])
        else:
            rejected.append({**row, STATS: stats})
    return kept, rejected[:budget]


def check_trace(trace_path, expected_trace):
    if not expected_trace:
        assert not trace_path.exists()
        return None
    actual_rows = read_jsonl(trace_path)
    for actual, expected in zip(actual_rows, expected_trace, strict=True):
        for key in ("id", "domain", "text"):
            assert actual[key] == expected[key], (expected["id"], key)
        assert actual[STATS][COUNT] == expected[STATS][COUNT], expected["id"]
        # Tracer serializes ratios with pandas's default JSON float precision.
        assert isclose(actual[STATS][RATIO], expected[STATS][RATIO], abs_tol=5e-11, rel_tol=0), expected["id"]
    return sha256(trace_path)


def benchmark(arguments):
    output = arguments.output.resolve()
    output.mkdir(parents=True)
    overlay = [path.resolve() for path in arguments.pythonpath]
    failures = reproduce_failure(arguments, overlay, output) if arguments.smoke_run else []
    parent = arguments.dataset_run.resolve()
    source, reference, cache = reference_paths(parent)
    metadata = json.loads((parent / "results.json").read_text(encoding="utf-8"))
    expected_kept, expected_trace = expected_results(parent, source, arguments.trace_num)
    (index_path,) = cache.glob("*.bin")
    assert sha256(index_path) == metadata["index_sha256"]
    old_mtime = index_path.stat().st_mtime_ns
    assert sha256(source) == metadata["query_sha256"]
    assert sha256(reference) == metadata["reference_sha256"]

    checkout = arguments.after.resolve()

    def run_scenario(tag, workers, *, traced):
        trace_num = arguments.trace_num if traced else None
        metrics, kept = run(checkout, output, tag, source, reference, cache, overlay, workers, trace_num=trace_num)
        assert kept == expected_kept, tag
        assert metrics["export_sha256"] == metadata["retained_sha256"], tag
        for key in ("export_sha256", "stats_sha256"):
            assert metrics[key] == metadata["sessions"]["warm_index"]["after"][0][key], (tag, key)
        assert index_path.stat().st_mtime_ns == old_mtime, tag
        trace = output / tag / "trace" / f"sample_trace-{OP}.jsonl"
        metrics["trace_sha256"] = check_trace(trace, expected_trace if traced else [])
        return metrics

    timings = {name: [] for name in ("trace_off", "trace_on")}
    for repeat in range(arguments.repeats):
        for name in tuple(timings) if repeat % 2 == 0 else tuple(reversed(timings)):
            timings[name].append(run_scenario(f"{name}-{repeat}", 2, traced=name == "trace_on"))
    serial = run_scenario("trace-on-single-worker", 1, traced=True)
    assert all(item["trace_sha256"] == serial["trace_sha256"] for item in timings["trace_on"])

    rows = metadata["query_rows"]
    summary = {}
    for name, runs in timings.items():
        seconds = median(run["seconds"] for run in runs)
        summary[name] = {
            "median_seconds": seconds,
            "rows_per_second": rows / seconds,
            "peak_rss_mib": max(run["peak_process_tree_rss_mib"] for run in runs),
        }
    results = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": cli_dependencies(checkout, overlay),
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()
            for arm, directory in {"before": arguments.before, "after": checkout}.items()
        },
        "query_rows": rows,
        "query_sha256": metadata["query_sha256"],
        "index_sha256": metadata["index_sha256"],
        "trace_num": arguments.trace_num,
        "rejection_rows_traced": len(expected_trace),
        "retained": len(expected_kept),
        "baseline_failures": failures,
        "timed_scoring_workers": 2,
        "one_scoring_worker": serial,
        "sessions": timings,
        "summary": summary,
    }
    (output / "audit-results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "dataset-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path, help="Enable the baseline Windows worker-proxy reproduction")
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--trace-num", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    benchmark(parser.parse_args())
