"""Compare optional payload union with rewriting native scored Parquet shards."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from benchmark_multisuite_review import score_jobs, suite_options
from benchmark_ngram_cli import THRESHOLD, cli_dependencies, sha256
from benchmark_review_suite_reservations import review

SUITES = ("gsm8k", "paws-x-zh", "qqp")
RESERVATIONS = {"gsm8k": 64}
BUDGET = 319


def add_payload(inputs, output):
    enriched = []
    for i, path in enumerate(inputs):
        table = pq.read_table(path)
        if i in (0, 1):
            table = table.append_column("source_record", table["id"])
        if i in (1, 2):
            table = table.append_column("text_bytes", pc.binary_length(table["text"]))
        if i == 0:
            table = table.append_column("source_ordinal", pa.array(range(len(table)), type=pa.int64()))
        if i == 2:
            tags = pa.array([[domain] for domain in table["domain"].to_pylist()])
            table = table.append_column("audit_tags", tags)
        if i == 3:
            table = table.select(["domain", "id", "text"])
            table = table.append_column("source_partition", pa.repeat("shard-03", len(table)))
        target = output / path.name
        pq.write_table(table, target)
        enriched.append(target)
    return enriched


def confirm_legacy_rejection(checkout, output, paths):
    queue = output / "legacy-mismatch.parquet"
    result = subprocess.run(
        [
            sys.executable,
            "tools/postprocess/contamination_review.py",
            "--shards",
            *map(str, paths),
            "--budget",
            str(BUDGET),
            "--threshold",
            str(THRESHOLD),
            "--require-score-provenance",
            "--output",
            str(queue),
        ],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2 and "schema differs from the first shard" in result.stderr
    assert not queue.exists()


def materialize_aligned_shards(paths, output):
    output.mkdir()
    start = perf_counter()
    schema = pa.unify_schemas([pq.read_schema(path) for path in paths]).remove_metadata()
    written = []
    for i, path in enumerate(paths):
        table = pq.read_table(path)
        arrays = [
            table[field.name] if field.name in table.column_names else pa.nulls(len(table), type=field.type)
            for field in schema
        ]
        aligned = output / f"scored-{i:02}.parquet"
        pq.write_table(pa.Table.from_arrays(arrays, schema=schema), aligned)
        written.append(aligned)
    return written, perf_counter() - start


def compare(before, after, output, paths, repeats, scoring_seconds):
    output.mkdir()
    confirm_legacy_rejection(before, output, paths)
    trials = []
    for i in range(repeats):
        session = output / f"pair-{i}"
        session.mkdir()
        order = ("rewrite", "direct") if i % 2 == 0 else ("direct", "rewrite")
        queues = {}
        row = {}
        for mode in order:
            if mode == "rewrite":
                inputs, aligned_seconds = materialize_aligned_shards(paths, session / "rewritten")
                checkout = before
            else:
                inputs, aligned_seconds = paths, 0.0
                checkout = after
            metrics, queues[mode] = review(
                checkout, session, mode, inputs, BUDGET, RESERVATIONS, union_payload_columns=mode == "direct"
            )
            seconds = aligned_seconds + metrics["seconds"]
            row[mode] = {
                "alignment_seconds": aligned_seconds,
                "review_cli_seconds": metrics["seconds"],
                "scored_input_to_review_seconds": seconds,
            }
            if scoring_seconds is not None:
                row[mode]["score_and_review_seconds"] = scoring_seconds + seconds
        assert len(queues["direct"]) == BUDGET and queues["direct"].equals(queues["rewrite"])
        trials.append(row)
        print(
            f"{output.name} pair {i}: {row['rewrite']['scored_input_to_review_seconds']:.3f}s rewrite, "
            f"{row['direct']['scored_input_to_review_seconds']:.3f}s direct",
            flush=True,
        )
    return {
        "input_rows": sum(pq.read_metadata(path).num_rows for path in paths),
        "shards": len(paths),
        "legacy_rejects_the_unaligned_shards": True,
        "all_selected_rows_equal": True,
        "trials": trials,
        "summary": {
            mode: {field: median(row[mode][field] for row in trials) for field in trials[0][mode]}
            for mode in ("rewrite", "direct")
        },
    }


def benchmark(args):
    before, after = args.before.resolve(), args.after.resolve()
    prior, output = args.prepared_run.resolve(), args.output.resolve()
    output.mkdir(parents=True)
    source = sorted(prior.glob("input-*.parquet"))
    assert len(source) == 4
    original = prior / "round-0"
    refs = {name: prior / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    first_ref = next(iter(refs.values()))
    enriched = add_payload(source, output)
    scoring_root = output / "scoring"
    inputs = [(f"score-{i:02}", path, first_ref) for i, path in enumerate(enriched)]
    scoring, scoring_rss, _ = score_jobs(
        after,
        scoring_root,
        inputs,
        args.workers,
        scoring_root / "index-cache",
        suite_options(refs),
        concurrency=args.concurrency,
    )
    scored = sorted(scoring_root.glob("score-*/scored.parquet"))
    payloads = []
    for i, path in enumerate(scored):
        old = pq.read_table(original / f"score-{i:02}" / "scored.parquet")
        new = pq.read_table(path)
        assert new.select(old.schema.names).equals(old)
        extras = [name for name in new.schema.names if name not in old.schema.names]
        assert extras
        payloads.append(extras)
    assert len(scored) == len(source)
    native = compare(before, after, output / "native", scored, args.repeats, scoring)
    report = {
        "revisions": {
            label: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for label, checkout in (("before", before), ("after", after))
        },
        "dependencies": cli_dependencies(after, []),
        "query_sha256": [sha256(path) for path in source],
        "references_sha256": {name: sha256(path) for name, path in refs.items()},
        "source_payload_columns": payloads,
        "provenance_required": True,
        "concurrent_jobs": args.concurrency,
        "workers_per_job": args.workers,
        "native_scoring_seconds": scoring,
        "peak_native_scoring_rss_mib": scoring_rss,
        "review_budget": BUDGET,
        "native": native,
    }
    replicated_dir = output / "replicated"
    replicated_dir.mkdir()
    replicas = []
    for _ in range(args.scale):
        for source_path in scored:
            destination = replicated_dir / f"scored-{len(replicas):02}.parquet"
            shutil.copyfile(source_path, destination)
            replicas.append(destination)
    report["replicated"] = compare(before, after, output / "replay", replicas, args.repeats, None)
    (output / "payload-schema-union-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value["summary"] for key, value in report.items() if key in ("native", "replicated")}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "prepared-run", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scale", type=int, default=16)
    args = parser.parse_args()
    if min(args.concurrency, args.workers, args.repeats, args.scale) < 1:
        parser.error("use positive concurrency, worker, repetition, and scale values")
    benchmark(args)
