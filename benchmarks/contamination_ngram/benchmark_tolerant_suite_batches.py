"""Replay malformed stats through native multi-worker scoring and strict review."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs, suite_options
from benchmark_ngram_cli import sha256
from benchmark_review_shared_index import STATS
from benchmark_review_suite_reservations import review
from benchmark_shared_suite_index import RESERVATION, SUITES, load_output

BAD_ROWS = frozenset({0, 17, 127, 128, 255}) | frozenset(range(32, 40))
ROWS_PER_SHARD = 256
BATCH_SIZE = 8
REVIEW_BUDGET = 319


def make_inputs(prepared, output, fault_stride):
    paths = sorted(prepared.glob("input-*.parquet"))
    assert len(paths) == 4
    if fault_stride is None:
        paths = paths[:2]
    inputs = []
    valid_ids = []
    invalid_offsets = []
    for i, path in enumerate(paths):
        source = pq.read_table(path)
        if fault_stride is None:
            source = source.slice(0, ROWS_PER_SHARD)
            assert source.num_rows == ROWS_PER_SHARD
            bad_rows = BAD_ROWS
        else:
            bad_rows = set(range(fault_stride // 2, source.num_rows, fault_stride))
        stats = [None if j in bad_rows else {"input_ordinal": j} for j in range(source.num_rows)]
        destination = output / f"bad-stats-{i:02}.parquet"
        pq.write_table(source.append_column(STATS, pa.array(stats)), destination)
        inputs.append(destination)
        invalid_offsets.append(sorted(bad_rows))
        valid_ids.extend(row_id for j, row_id in enumerate(source["id"].to_pylist()) if j not in bad_rows)
    return inputs, valid_ids, invalid_offsets


def replay(checkout, output, inputs, refs, cache, valid_ids, batch_size):
    output.mkdir()
    jobs = [(f"score-{i:02}", path, next(iter(refs.values()))) for i, path in enumerate(inputs)]
    options = {**suite_options(refs), "skip_op_error": True, "batch_size": batch_size}
    seconds, rss, _ = score_jobs(checkout, output / "jobs", jobs, 2, cache, options, concurrency=len(jobs))
    paths, scored, retained = load_output(output / "jobs")
    merge, queue = review(checkout, output, "reserved", paths, REVIEW_BUDGET, RESERVATION)
    assert scored["id"].to_pylist() == valid_ids and len(queue) == REVIEW_BUDGET
    return (
        scored,
        retained,
        queue,
        {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
            "seconds": seconds + merge["seconds"],
            "peak_scoring_rss_mib": rss,
        },
    )


def benchmark(args):
    prepared = args.prepared_run.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    inputs, valid_ids, invalid_offsets = make_inputs(prepared, output, args.fault_stride)
    refs = {name: prepared / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    cache = args.warm_cache.resolve()
    checkouts = {"baseline": args.before.resolve(), "candidate": args.after.resolve()}
    batch_size = args.batch_size or (BATCH_SIZE if args.fault_stride is None else 1000)
    trials = {name: [] for name in checkouts}
    expected = None
    for repeat in range(args.repeats):
        order = tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts))
        for name in order:
            session = output / (name if args.repeats == 1 else f"{repeat}-{name}")
            scored, retained, queue, metrics = replay(
                checkouts[name], session, inputs, refs, cache, valid_ids, batch_size
            )
            if expected is None:
                expected = scored, retained, queue
            assert scored.equals(expected[0]) and retained == expected[1] and queue.equals(expected[2]), session
            trials[name].append(metrics)
            print(f"{session.name}: {metrics['seconds']:.3f}s through review", flush=True)
    input_rows = sum(pq.read_metadata(path).num_rows for path in inputs)
    summary = {
        name: {
            "revision": runs[0]["revision"],
            "seconds": median(run["seconds"] for run in runs),
            "peak_scoring_rss_mib": max(run["peak_scoring_rss_mib"] for run in runs),
        }
        for name, runs in trials.items()
    }
    report = {
        "input_rows": input_rows,
        "bad_row_offsets_by_shard": invalid_offsets,
        "skipped": sum(map(len, invalid_offsets)),
        "scored_rows": len(expected[0]),
        "retained_rows": len(expected[1]),
        "review_rows": len(expected[2]),
        "batch_size": batch_size,
        "scoring_jobs": len(inputs),
        "workers_per_job": 2,
        "equal_ordered_scores_retained_ids_and_queue": True,
        "input_sha256": [sha256(path) for path in inputs],
        **summary,
        "trials": trials,
    }
    if args.fault_stride is None:
        report["bad_row_offsets_per_input"] = sorted(BAD_ROWS)
    (output / "tolerant-suite-batches-fault-replay.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "warm-cache", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument(
        "--fault-stride", type=int, help="Inject one null stats row per stride on all four full shards."
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("use positive repeats and batch size")
    if args.fault_stride is not None and args.fault_stride < 2:
        parser.error("use a fault stride of at least two rows")
    benchmark(args)
