"""Measure projected MinHash cache reuse across oversampling seeds and worker counts."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import median

from benchmark_exact_document import cache_manifest, stage_times
from benchmark_indexed_minhash_workflow import MINHASH, minhash_files
from benchmark_multilingual import digest, run
from benchmark_reshuffled_exact_document import prepare

PHASES = (("cold", 17, 2), ("reseeded", 47, 4))
SIGNATURE = "__dj__minhash"


def read_times(path):
    messages = path.read_text(encoding="utf-8")
    match = re.search(r"OP \[document_minhash_deduplicator\] Done in ([\d.]+)s\. Left (\d+) samples", messages)
    if not match:
        raise ValueError(f"Missing MinHash timing in {path}")
    return {**stage_times(path), "minhash_seconds": float(match[1]), "kept_rows": int(match[2])}


def main(args):
    args.output.mkdir(parents=True)
    source = args.output / "input.parquet"
    prepare(args, source)
    sample_count = args.documents + args.documents // 2
    checkouts = {"before": args.before, "after": args.after}
    references = {}
    trials = {arm: [] for arm in checkouts}
    filename = args.output / "benchmark.json"
    report = {
        "source_sha256": digest(args.source)["sha256"],
        "input_sha256": digest(source)["sha256"],
        "physical_rows": args.documents,
        "logical_rows": sample_count,
        "payload_bytes": args.payload_bytes,
        "text_repeat": args.text_repeat,
        "trace_budget": 319,
        "phases": PHASES,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": trials,
    }
    for index in range(args.pairs):
        for arm in checkouts if index % 2 == 0 else reversed(checkouts):
            pair_dir = args.output / f"{index}-{arm}"
            pair_dir.mkdir()
            cache = pair_dir / "reader-cache"
            pair = {}
            for phase, seed, workers in PHASES:
                metrics = run(
                    checkouts[arm],
                    source,
                    pair_dir / phase,
                    workers,
                    sample_count,
                    [],
                    use_cache=True,
                    cache_directory=cache,
                    trace_num=319,
                    trace_operators=(MINHASH,),
                    read_stage_times=read_times,
                    pipeline=[
                        {"random_selector": {"select_num": sample_count, "seed": seed}},
                        {
                            MINHASH: {
                                "work_dir": (pair_dir / "operator-work").as_posix(),
                                "tokenization": "character",
                                "window_size": 6,
                                "num_permutations": 64,
                                "jaccard_threshold": 0.7,
                            }
                        },
                    ],
                )
                assert metrics["trace"][MINHASH]["lines"] == 319
                signatures = {key: metrics[key] for key in ("retained", "trace")}
                assert references.setdefault(phase, signatures) == signatures
                files = minhash_files(cache, cache_manifest(cache))
                assert files and all(entry["columns"] == [SIGNATURE] for entry in files.values())
                metrics["signature_cache"] = files
                pair[phase] = metrics
                print(arm, index, phase, json.dumps(metrics), flush=True)
            pair["signature_shards_reused"] = pair["cold"]["signature_cache"] == pair["reseeded"]["signature_cache"]
            trials[arm].append(pair)
            filename.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["medians"] = {
        arm: {
            phase: {
                key: median(trial[phase][key] for trial in runs)
                for key in ("seconds", "minhash_seconds", "rows_per_second", "peak_process_tree_rss_mib")
            }
            for phase, _, _ in PHASES
        }
        for arm, runs in trials.items()
    }
    filename.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--documents", type=int, default=8192)
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--text-repeat", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    main(parser.parse_args())
