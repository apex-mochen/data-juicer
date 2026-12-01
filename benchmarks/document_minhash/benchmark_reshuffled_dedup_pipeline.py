"""Measure cache reuse through sampling, exact deduplication, and MinHash."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_exact_document import cache_manifest
from benchmark_indexed_minhash_workflow import EXACT, MINHASH, matching_outputs, read_times
from benchmark_multilingual import digest, run
from benchmark_reshuffled_exact_document import expected_positions

PHASES = (("cold", 17, 2), ("reseeded", 47, 4))
HASH_COLUMNS = {EXACT: "__dj__hash", MINHASH: "__dj__minhash"}
EXACT_VARIANTS = 1024
NEAR_VARIANTS = 512


def prepare(args, destination, change_representatives):
    source = pq.read_table(args.source, columns=["text"])
    unique = dict.fromkeys(text.strip() for text in source["text"].to_pylist() if text.strip())
    texts = [" ".join([text] * args.text_repeat) for text in list(unique)[: args.documents]]
    if len(texts) < args.documents:
        raise ValueError("The source does not have enough distinct texts")
    long_texts = [text for text in texts[: -NEAR_VARIANTS - EXACT_VARIANTS] if len(text) >= 256]
    if len(long_texts) < NEAR_VARIANTS:
        raise ValueError("The source does not have enough long samples to construct near duplicates")
    texts[-NEAR_VARIANTS:] = [f"{text} (variant {i})" for i, text in enumerate(long_texts[:NEAR_VARIANTS])]
    if change_representatives:
        texts[-NEAR_VARIANTS - EXACT_VARIANTS : -NEAR_VARIANTS] = texts[:EXACT_VARIANTS]
    payloads = [
        hashlib.shake_256(f"payload-{position}".encode()).hexdigest(args.payload_bytes // 2)
        for position in range(len(texts))
    ]
    pq.write_table(
        pa.table({"text": texts, "position": range(len(texts)), "payload": payloads}),
        destination,
        row_group_size=4096,
    )
    return texts


def signature_files(cache):
    stages = {op: {} for op in HASH_COLUMNS}
    for name, entry in cache_manifest(cache).items():
        with pa.memory_map(str(cache / name), "r") as handle:
            stream = pa.ipc.open_stream(handle)
            columns = stream.schema.names
            for op, hash_column in HASH_COLUMNS.items():
                if columns == [hash_column]:
                    stages[op][name] = {**entry, "rows": sum(batch.num_rows for batch in stream)}
    return stages


def measure_cohort(args, report, label, changes):
    cohort = args.output / label
    cohort.mkdir()
    source = cohort / "input.parquet"
    texts = prepare(args, source, changes)
    sample_count = args.documents + args.documents // 2
    expected = {phase: expected_positions(texts, sample_count, seed) for phase, seed, _ in PHASES}
    representative_changes = len(set(expected["cold"]).difference(expected["reseeded"]))
    assert bool(representative_changes) == changes
    checkouts = {"before": args.before, "after": args.after}
    records = {arm: [] for arm in checkouts}
    result = {
        "input": digest(source),
        "physical_rows": len(texts),
        "logical_rows": sample_count,
        "exact_retained": len(expected["cold"]),
        "exact_representatives_replaced": representative_changes,
        "runs": records,
    }
    report["cohorts"][label] = result
    reference = {}
    for trial in range(args.pairs):
        for arm in checkouts if trial % 2 == 0 else reversed(checkouts):
            pair_dir = cohort / f"{trial}-{arm}"
            pair_dir.mkdir()
            cache = pair_dir / "reader-cache"
            pair = {}
            for phase, seed, workers in PHASES:
                job = pair_dir / phase
                metrics = run(
                    checkouts[arm],
                    source,
                    job,
                    workers,
                    sample_count,
                    [],
                    use_cache=True,
                    cache_directory=cache,
                    trace_num=319,
                    trace_operators=(EXACT, MINHASH),
                    read_stage_times=read_times,
                    pipeline=[
                        {"random_selector": {"select_num": sample_count, "seed": seed}},
                        {EXACT: {}},
                        {
                            MINHASH: {
                                "tokenization": "character",
                                "window_size": 6,
                                "num_permutations": 64,
                                "jaccard_threshold": 0.7,
                            }
                        },
                    ],
                )
                outputs = matching_outputs(metrics)
                assert reference.setdefault(phase, outputs) == outputs
                assert metrics[f"{EXACT}_retained"] == len(expected[phase])
                assert 0 < metrics["trace"][MINHASH]["lines"] <= 319
                assert metrics["trace"][EXACT]["lines"] == 319
                metrics["signature_cache"] = signature_files(cache)
                assert all(metrics["signature_cache"].values()), metrics["signature_cache"]
                pair[phase] = metrics
                # The report preserves the full ordered export's digest.
                (job / "retained.jsonl").unlink()
                elapsed = round(metrics["seconds"], 3)
                counts = {op: len(files) for op, files in metrics["signature_cache"].items()}
                print(label, trial, arm, phase, elapsed, counts, flush=True)
            pair["cache_reused"] = {
                op: pair["cold"]["signature_cache"][op] == pair["reseeded"]["signature_cache"][op]
                for op in HASH_COLUMNS
            }
            records[arm].append(pair)
            save(args.output, report)
    keys = (
        "seconds",
        "rows_per_second",
        f"{EXACT}_seconds",
        f"{MINHASH}_seconds",
        "peak_process_tree_rss_mib",
    )
    result["medians"] = {
        arm: {phase: {key: median(pair[phase][key] for pair in pairs) for key in keys} for phase, _, _ in PHASES}
        for arm, pairs in records.items()
    }


def save(output, report):
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    report = {
        "source": digest(args.source),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "pyarrow": pa.__version__,
        "phases": PHASES,
        "payload_bytes": args.payload_bytes,
        "text_repeat": args.text_repeat,
        "trace_budget_per_operator": 319,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in (("before", args.before), ("after", args.after))
        },
        "cohorts": {},
    }
    if args.cohort in ("both", "stable"):
        measure_cohort(args, report, "stable", False)
    if args.cohort in ("both", "changing"):
        measure_cohort(args, report, "changing", True)
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--documents", type=int, default=8192)
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--text-repeat", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--cohort", choices=("both", "stable", "changing"), default="both")
    main(parser.parse_args())
