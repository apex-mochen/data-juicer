"""Reproduce signed multi-suite scoring and review on independent Parquet jobs."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, run, sha256
from benchmark_review_provenance_cost import merge_review, split_input
from benchmark_review_shared_index import BUILD_LOG, PROVENANCE, RATIO, STATS

COUNT = "contamination_ngram_count"
BREAKDOWN = "contamination_breakdown"


def split_references(reference, output, suites):
    paths = {f"suite_{i}": output / f"reference-{i}.jsonl" for i in range(suites)}
    with ExitStack() as stack:
        writers = [stack.enter_context(path.open("wb")) for path in paths.values()]
        with reference.open("rb") as source:
            for i, line in enumerate(source):
                writers[i % suites].write(line)
    return paths


def score_jobs(checkout, session, jobs, workers, cache, options, *, concurrency=None, hash_outputs=True):
    session.mkdir()
    parent = psutil.Process()
    peak = 0
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency or len(jobs)) as pool:
        futures = [
            pool.submit(
                run,
                checkout,
                session,
                tag,
                inputs,
                ref,
                cache,
                [],
                workers,
                scored_parquet=True,
                scoring_options=options,
                hash_outputs=hash_outputs,
            )
            for tag, inputs, ref in jobs
        ]
        while any(not future.done() for future in futures):
            rss = 0
            for child in parent.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak = max(peak, rss)
            sleep(0.05)
        results = [future.result() for future in futures]
    return perf_counter() - start, peak / 2**20, results


def suite_options(refs):
    return {
        "benchmark_path": None,
        "benchmark_suites": {name: path.as_posix() for name, path in refs.items()},
        "record_score_provenance": True,
    }


def replay(checkout, session, shards, refs, workers, budget, *, batched):
    cache = session / "index-cache"
    first_ref = next(iter(refs.values()))
    tasks = [(f"score-{part:02}", path, first_ref) for part, path in enumerate(shards)]
    # The single-reference field is explicitly disabled in a named-suite recipe.
    options = {**suite_options(refs), "batch_mode": batched}
    seconds, peak_rss, jobs = score_jobs(
        checkout,
        session,
        tasks,
        workers,
        cache,
        options,
    )
    scored_paths = [session / job["tag"] / "scored.parquet" for job, _ in jobs]
    merge, queue = merge_review(checkout, session, scored_paths, [], budget, signed=True)
    scored = pa.concat_tables([pq.read_table(path) for path in scored_paths])
    retained = [row for _, ids in jobs for row in ids]
    scores = scored[STATS].to_pylist()
    rejected = [i for i, stat in enumerate(scores) if stat[RATIO] > THRESHOLD]
    rejected.sort(key=lambda i: (-scores[i][RATIO], -scores[i][COUNT], i))
    queue = pq.read_table(queue)
    assert queue.equals(scored.take(rejected[:budget]))
    cache_files = sorted(cache.glob("*.bin"))
    assert len(cache_files) == len(refs)
    logs = [(path.parent / "cli.log").read_text(encoding="utf-8", errors="replace") for path in scored_paths]
    builds = sum(log.count(BUILD_LOG) for log in logs)
    assert builds == len(refs)
    fingerprints = {stat[PROVENANCE] for stat in scores}
    (fingerprint,) = fingerprints
    return (
        {
            "pipeline_seconds": seconds + merge["seconds"],
            "peak_scoring_process_tree_rss_mib": peak_rss,
            "cache_builds": builds,
            "cache_hashes": [sha256(path) for path in cache_files],
            "score_provenance": fingerprint,
            "scoring_jobs": [job for job, _ in jobs],
            "merge": merge,
        },
        scored,
        retained,
        queue,
    )


def validate_independent_scores(checkout, output, shards, refs, workers, expected, retained):
    jobs = [(name, shards, path) for name, path in refs.items()]
    score_jobs(checkout, output, jobs, workers, None, {})
    ids = expected["id"]
    rows = expected[STATS].to_pylist()
    for name in refs:
        table = pq.read_table(output / name / "scored.parquet")
        assert table["id"].equals(ids)
        for actual, independently_scored in zip(rows, table[STATS].to_pylist(), strict=True):
            assert actual[BREAKDOWN]["suites"][name] == {
                "ratio": independently_scored[RATIO],
                "ngram_count": independently_scored[COUNT],
            }
    for stat in rows:
        scores = stat[BREAKDOWN]["suites"].values()
        assert stat[RATIO] == max(score["ratio"] for score in scores)
        assert stat[COUNT] == max(score["ngram_count"] for score in scores)
    assert retained == [row_id for row_id, stat in zip(ids.to_pylist(), rows, strict=True) if stat[RATIO] <= THRESHOLD]


def probe_replacement(checkout, output, workers, budget):
    output.mkdir()
    reference = output / "reference.txt"
    unchanged = output / "unchanged.txt"
    reference.write_text("abcdefghijklmnop", encoding="utf-8")
    unchanged.write_text("some unrelated words", encoding="utf-8")
    refs = {"changed": reference, "stable": unchanged}
    query = output / "query.parquet"
    pq.write_table(pa.table({"id": [0, 1], "text": ["abcdefghijklmnop", "qrstuvwxyzABCDEF"]}), query)
    options = suite_options(refs)
    cache = output / "index-cache"
    run(checkout, output, "old", query, reference, cache, [], workers, scored_parquet=True, scoring_options=options)
    stat = reference.stat()
    reference.write_text("qrstuvwxyzABCDEF", encoding="utf-8")
    os.utime(reference, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (reference.stat().st_size, reference.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    run(checkout, output, "new", query, reference, cache, [], workers, scored_parquet=True, scoring_options=options)
    old = output / "old" / "scored.parquet"
    new = output / "new" / "scored.parquet"
    scores = [[row[RATIO] for row in pq.read_table(path)[STATS].to_pylist()] for path in (old, new)]
    assert scores == [[1.0, 0.0], [0.0, 1.0]]
    _, queue = merge_review(checkout, output, [old], [], budget, signed=True)
    previous = sha256(queue)
    completed = subprocess.run(
        [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--budget",
            str(budget),
            "--threshold",
            str(THRESHOLD),
            "--output",
            str(queue),
            "--require-score-provenance",
            "--shards",
            str(old),
            str(new),
        ],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0 and "score provenance differs" in completed.stderr
    assert sha256(queue) == previous
    assert len(list(cache.glob("*.bin"))) == 3
    return {"scores": scores, "cache_files": 3, "rejected_mixed_scores_preserved_existing_queue": True}


def known_copies(prepared_query, reference, scored, retained, queue, count):
    # The corpus preparer replaces the first query texts with reference texts.
    samples = pq.read_table(prepared_query, columns=["id", "text"]).slice(0, count)
    with reference.open(encoding="utf-8") as stream:
        copied_text = [json.loads(next(stream))["text"] for _ in range(count)]
    assert samples["text"].to_pylist() == copied_text
    ids = set(samples["id"].to_pylist())
    assert len(ids) == count
    observed = {row["id"]: row["text"] for row in scored.select(["id", "text"]).to_pylist() if row["id"] in ids}
    assert observed == dict(zip(samples["id"].to_pylist(), copied_text, strict=True))
    return {
        "prepared_query_sha256": sha256(prepared_query),
        "known_exact_copies": count,
        "removed_by_filter": count - len(ids.intersection(retained)),
        "selected_for_review": len(ids.intersection(queue["id"].to_pylist())),
    }


def benchmark(args):
    checkout, output = args.checkout.resolve(), args.output.resolve()
    query, reference = args.query.resolve(), args.reference.resolve()
    output.mkdir(parents=True)
    row_count, shards = split_input(query, output, args.jobs)
    refs = split_references(reference, output, args.suites)
    trials = {"scalar": [], "batched": []}
    expected = None
    for repeat in range(args.repeats):
        modes = tuple(trials) if repeat % 2 == 0 else tuple(reversed(trials))
        for mode in modes:
            tag = f"{repeat}-{mode}"
            result, scored, retained, queue = replay(
                checkout, output / tag, shards, refs, args.workers, args.budget, batched=mode == "batched"
            )
            assert scored.num_rows == row_count and queue.num_rows == args.budget
            if expected is None:
                expected = scored, retained, queue
            assert scored.equals(expected[0]) and retained == expected[1] and queue.equals(expected[2]), tag
            trials[mode].append(result)
            print(f"{tag}: {result['pipeline_seconds']:.3f}s through review", flush=True)

    validate_independent_scores(checkout, output / "single-suite", shards, refs, args.workers, expected[0], expected[1])
    summary = {}
    for mode, samples in trials.items():
        seconds = median(sample["pipeline_seconds"] for sample in samples)
        summary[mode] = {
            "median_pipeline_seconds": seconds,
            "input_rows_per_second": row_count / seconds,
            "max_sampled_scoring_rss_mib": max(sample["peak_scoring_process_tree_rss_mib"] for sample in samples),
        }
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "dependencies": cli_dependencies(checkout, []),
        "query_rows": row_count,
        "query_sha256": sha256(query),
        "reference_sha256": sha256(reference),
        "suite_sha256": {name: sha256(path) for name, path in refs.items()},
        "jobs": args.jobs,
        "workers_per_job": args.workers,
        "review_rows": args.budget,
        "retained_rows": len(expected[1]),
        "all_suite_scores_match_independent_scorers": True,
        "all_scored_and_review_rows_equal": True,
        "summary": summary,
        "trials": trials,
        "replacement": probe_replacement(checkout, output / "reference-replacement", args.workers, args.budget),
    }
    if args.prepared_query is not None:
        report["known_copies"] = known_copies(args.prepared_query, reference, *expected, args.known_copies)
    (output / "multisuite-review-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "query", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--suites", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prepared-query", type=Path, help="Optional query file before the ranked-trace shuffle")
    parser.add_argument("--known-copies", type=int, default=319)
    args = parser.parse_args()
    if min(args.jobs, args.suites, args.workers, args.budget, args.repeats, args.known_copies) < 1:
        parser.error("jobs, suites, workers, budget, repeats, and known copies must be positive")
    benchmark(args)
