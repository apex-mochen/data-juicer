"""Measure exact hash reuse across seeded oversampling runs in the public CLI."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_exact_document import stage_times
from benchmark_filtered_exact_document import hash_files
from benchmark_multilingual import digest, run

EXACT = "document_deduplicator"
SEEDS = (17, 47)


def exact_times(log):
    result = stage_times(log)
    done = re.search(r"OP \[document_deduplicator\] Done in ([\d.]+)s", log.read_text(encoding="utf-8"))
    result["exact_seconds"] = float(done[1])
    return result


def prepare(args, destination):
    table = pq.read_table(args.source, columns=["text"]).slice(0, args.documents)
    assert len(table) == args.documents
    texts = [(" " + text) * args.text_repeat for text in table["text"].to_pylist()]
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


def expected_positions(texts, sample_count, seed):
    original_indices = np.random.default_rng(seed).permutation(len(texts))
    order = np.resize(original_indices, sample_count)
    first = {}
    for position in order:
        first.setdefault(texts[position].strip(), position)
    return list(first.values())


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    texts = prepare(args, source)
    sample_count = args.documents + args.documents // 2
    expected = {seed: expected_positions(texts, sample_count, seed) for seed in SEEDS}
    assert expected[SEEDS[0]] != expected[SEEDS[1]]
    checkouts = {"before": args.before, "after": args.after}
    references = {}
    records = {arm: [] for arm in checkouts}
    filename = args.output / "benchmark.json"
    result = {
        "source_sha256": digest(args.source)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "physical_rows": args.documents,
        "logical_rows": sample_count,
        "payload_bytes": args.payload_bytes,
        "text_repeat": args.text_repeat,
        "workers": args.workers,
        "seeds": SEEDS,
        "trace_budget": 319,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": records,
    }
    for index in range(args.pairs):
        for arm in checkouts if index % 2 == 0 else reversed(checkouts):
            pair_dir = args.output / f"{index}-{arm}"
            cache_dir = pair_dir / "reader-cache"
            pair_dir.mkdir()
            sessions = []
            for seed in SEEDS:
                job = pair_dir / f"seed-{seed}"
                metrics = run(
                    checkouts[arm],
                    source,
                    job,
                    args.workers,
                    sample_count,
                    [],
                    use_cache=True,
                    cache_directory=cache_dir,
                    trace_num=319,
                    trace_operators=(EXACT,),
                    read_stage_times=exact_times,
                    pipeline=[
                        {"random_selector": {"select_num": sample_count, "seed": seed}},
                        {EXACT: {"work_dir": (pair_dir / "operator-work").as_posix()}},
                    ],
                )
                with (job / "retained.jsonl").open(encoding="utf-8") as exported:
                    actual = [json.loads(row)["position"] for row in exported]
                assert actual == expected[seed], (arm, index, seed)
                assert metrics["trace"][EXACT]["lines"] == 319, metrics["trace"]
                signatures = {key: metrics[key] for key in ("retained", "trace")}
                assert references.setdefault(seed, signatures) == signatures
                metrics["hash_cache"] = hash_files(cache_dir)
                assert metrics["hash_cache"] and all(
                    entry["columns"] == ["__dj__hash"] for entry in metrics["hash_cache"].values()
                ), (arm, index, seed, metrics["hash_cache"])
                sessions.append(metrics)
                print(arm, index, seed, json.dumps(metrics), flush=True)
            records[arm].append(
                {
                    "cold": sessions[0],
                    "reseeded": sessions[1],
                    "hash_shards_reused": sessions[0]["hash_cache"] == sessions[1]["hash_cache"],
                }
            )
            filename.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["medians"] = {
        arm: {
            phase: {
                key: median(pair[phase][key] for pair in pairs)
                for key in ("seconds", "exact_seconds", "rows_per_second", "peak_process_tree_rss_mib")
            }
            for phase in ("cold", "reseeded")
        }
        for arm, pairs in records.items()
    }
    filename.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--documents", type=int, default=16384)
    parser.add_argument("--payload-bytes", type=int, default=4096)
    parser.add_argument("--text-repeat", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    main(parser.parse_args())
