"""Replay malformed stats through native multi-worker scoring and strict review."""

import argparse
import json
import subprocess
from pathlib import Path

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


def make_inputs(prepared, output):
    paths = sorted(prepared.glob("input-*.parquet"))[:2]
    assert len(paths) == 2
    inputs = []
    valid_ids = []
    for i, path in enumerate(paths):
        source = pq.read_table(path).slice(0, ROWS_PER_SHARD)
        assert source.num_rows == ROWS_PER_SHARD
        stats = [None if j in BAD_ROWS else {"input_ordinal": j} for j in range(source.num_rows)]
        destination = output / f"bad-stats-{i:02}.parquet"
        pq.write_table(source.append_column(STATS, pa.array(stats)), destination)
        inputs.append(destination)
        valid_ids.extend(row_id for j, row_id in enumerate(source["id"].to_pylist()) if j not in BAD_ROWS)
    return inputs, valid_ids


def replay(checkout, output, inputs, refs, cache, valid_ids):
    output.mkdir()
    jobs = [(f"score-{i:02}", path, next(iter(refs.values()))) for i, path in enumerate(inputs)]
    options = {**suite_options(refs), "skip_op_error": True, "batch_size": BATCH_SIZE}
    seconds, rss, _ = score_jobs(checkout, output / "jobs", jobs, 2, cache, options, concurrency=2)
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
    inputs, valid_ids = make_inputs(prepared, output)
    refs = {name: prepared / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    cache = args.warm_cache.resolve()
    before = replay(args.before.resolve(), output / "baseline", inputs, refs, cache, valid_ids)
    after = replay(args.after.resolve(), output / "candidate", inputs, refs, cache, valid_ids)
    assert before[0].equals(after[0]) and before[1] == after[1] and before[2].equals(after[2])
    report = {
        "input_rows": ROWS_PER_SHARD * len(inputs),
        "bad_row_offsets_per_input": sorted(BAD_ROWS),
        "skipped": len(inputs) * len(BAD_ROWS),
        "scored_rows": len(after[0]),
        "retained_rows": len(after[1]),
        "review_rows": len(after[2]),
        "batch_size": BATCH_SIZE,
        "workers_per_job": 2,
        "equal_ordered_scores_retained_ids_and_queue": True,
        "input_sha256": [sha256(path) for path in inputs],
        "baseline": before[3],
        "candidate": after[3],
    }
    (output / "tolerant-suite-batches-fault-replay.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "warm-cache", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    benchmark(parser.parse_args())
