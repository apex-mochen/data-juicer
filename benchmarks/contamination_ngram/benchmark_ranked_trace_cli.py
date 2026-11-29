"""Measure one global rejection review budget over ordered Parquet shards."""

import argparse
import json
import platform
import random
import subprocess
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from benchmark_audit_cli import COUNT, RATIO, STATS, check_trace, reference_paths
from benchmark_ngram_cli import OP, THRESHOLD, cli_dependencies, read_jsonl, run, sha256

SEED = 239


def prepare(dataset_run, output, shard_count, budget):
    source, reference, cache = reference_paths(dataset_run)
    metadata = json.loads((dataset_run / "results.json").read_text(encoding="utf-8"))
    assert sha256(source) == metadata["query_sha256"]
    assert sha256(reference) == metadata["reference_sha256"]
    table = pq.read_table(source)
    rows = table.to_pylist()
    audit = dataset_run / "audit-before"
    scores = read_jsonl(audit / "retained_stats.jsonl")
    assert [row["id"] for row in read_jsonl(audit / "retained.jsonl")] == [row["id"] for row in rows]
    injected = {row["id"] for row in rows[: metadata["injected_positives_detected"]]}
    assert len(rows) == len(scores) == metadata["query_rows"]
    assert all(fields[STATS][RATIO] == 1.0 for fields in scores[: len(injected)])

    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    table = table.take(order)
    combined = output / "combined.parquet"
    pq.write_table(table, combined)
    shards = []
    for i in range(shard_count):
        first = i * len(rows) // shard_count
        end = (i + 1) * len(rows) // shard_count
        path = output / f"part-{i:02}.parquet"
        pq.write_table(table.slice(first, end - first), path)
        shards.append(path)

    retained = []
    rejected = []
    for i in order:
        stats = scores[i][STATS]
        if stats[RATIO] <= THRESHOLD:
            retained.append(rows[i]["id"])
        else:
            rejected.append({**rows[i], STATS: stats})
    ranked = sorted(rejected, key=lambda row: (-row[STATS][RATIO], -row[STATS][COUNT]))
    return (
        combined,
        shards,
        reference,
        cache,
        metadata,
        retained,
        injected,
        {
            "input_order": rejected[:budget],
            "highest_overlap": ranked[:budget],
        },
    )


def verify_all_scores(dataset_run, output, checkout, overlay, shards, budget):
    _, reference, cache = reference_paths(dataset_run)
    audit = dataset_run / "audit-before"
    expected = {
        row["id"]: fields
        for row, fields in zip(
            read_jsonl(audit / "retained.jsonl"), read_jsonl(audit / "retained_stats.jsonl"), strict=True
        )
    }
    tag = "ranked-all-scores"
    metrics, ordered_ids = run(
        checkout,
        output,
        tag,
        shards,
        reference,
        cache,
        overlay,
        2,
        threshold=1.0,
        trace_num=budget,
        trace_order="highest_overlap",
    )
    assert len(ordered_ids) == len(expected) and set(ordered_ids) == set(expected)
    scores = read_jsonl(output / tag / "retained_stats.jsonl")
    assert scores == [expected[row_id] for row_id in ordered_ids]
    assert not (output / tag / "trace" / f"sample_trace-{OP}.jsonl").exists()
    return metrics


def benchmark(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    combined, shards, reference, cache, metadata, retained, injected, expected = prepare(
        args.dataset_run.resolve(), output, args.shards, args.trace_num
    )
    (index_path,) = cache.glob("*.bin")
    assert sha256(index_path) == metadata["index_sha256"]
    index_mtime = index_path.stat().st_mtime_ns
    overlay = [path.resolve() for path in args.pythonpath]
    checkouts = {"input_order": args.before.resolve(), "highest_overlap": args.after.resolve()}

    def run_checked(policy, tag, sources):
        metrics, kept = run(
            checkouts[policy],
            output,
            tag,
            sources,
            reference,
            cache,
            overlay,
            2,
            trace_num=args.trace_num,
            trace_order=policy if policy == "highest_overlap" else None,
        )
        assert kept == retained, tag
        assert index_path.stat().st_mtime_ns == index_mtime, tag
        trace_file = output / tag / "trace" / f"sample_trace-{OP}.jsonl"
        metrics["trace_sha256"] = check_trace(trace_file, expected[policy])
        metrics["injected_copies_traced"] = sum(row["id"] in injected for row in read_jsonl(trace_file))
        return metrics

    sessions = {policy: [] for policy in expected}
    for repeat in range(args.repeats):
        for policy in tuple(expected) if repeat % 2 == 0 else tuple(reversed(expected)):
            sessions[policy].append(run_checked(policy, f"{policy}-{repeat}", shards))
    single_file = run_checked("highest_overlap", "highest-overlap-single-file", combined)
    for policy, results in sessions.items():
        assert len({result["trace_sha256"] for result in results}) == 1, policy
    for key in ("export_sha256", "stats_sha256"):
        assert {result[key] for results in sessions.values() for result in results} == {single_file[key]}, key
    assert single_file["trace_sha256"] == sessions["highest_overlap"][0]["trace_sha256"]
    assert sha256(index_path) == metadata["index_sha256"]

    summary = {}
    for policy, results in sessions.items():
        median_seconds = median(result["seconds"] for result in results)
        found = results[0]["injected_copies_traced"]
        summary[policy] = {
            "median_seconds": median_seconds,
            "rows_per_second": metadata["query_rows"] / median_seconds,
            "peak_rss_mib": max(result["peak_process_tree_rss_mib"] for result in results),
            "known_copies_in_trace": found,
            "known_copy_recall": found / len(injected),
        }
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": cli_dependencies(checkouts["highest_overlap"], overlay),
        "revisions": {
            policy: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for policy, path in checkouts.items()
        },
        "shuffle_seed": SEED,
        "query_rows": metadata["query_rows"],
        "reference_rows": metadata["reference_rows"],
        "trace_budget": args.trace_num,
        "injected_copies": len(injected),
        "retained_rows": len(retained),
        "index_sha256": metadata["index_sha256"],
        "shards": [{"rows": pq.read_metadata(path).num_rows, "sha256": sha256(path)} for path in shards],
        "scoring_workers": 2,
        "sharded_sessions": sessions,
        "ranked_single_file": single_file,
        "all_rows_audit": verify_all_scores(
            args.dataset_run.resolve(), output, checkouts["highest_overlap"], overlay, shards, args.trace_num
        ),
        "summary": summary,
    }
    (output / "ranked-trace-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "dataset-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--trace-num", type=int, default=319)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    benchmark(parser.parse_args())
