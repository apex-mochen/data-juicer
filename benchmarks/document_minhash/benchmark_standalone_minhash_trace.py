"""Run a larger traced standalone MinHash recipe with repeated public documents."""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest, prepare, read_corpora, run


def input_for_benchmark(path, output, documents, copies, with_uid, payload_bytes=0, order="adjacent"):
    source = pq.read_table(path, columns=["id", "domain", "text"])
    if order == "source":
        if documents > source.num_rows:
            raise ValueError(f"Found {source.num_rows} source rows, expected {documents}")
        rows = source.slice(0, documents)
    else:
        positions = []
        seen = set()
        for index, text in enumerate(source["text"].to_pylist()):
            if not text or text in seen:
                continue
            positions.append(index)
            seen.add(text)
            if len(positions) == documents:
                break
        if len(positions) != documents:
            raise ValueError(f"Found {len(positions)} distinct texts, expected {documents}")
        row_positions = np.repeat(positions, copies) if order == "adjacent" else np.tile(positions, copies)
        rows = source.take(pa.array(row_positions))
    if payload_bytes:
        payload = pa.array([key.ljust(payload_bytes, "_") for key in rows["id"].to_pylist()])
        rows = rows.append_column("raw_metadata", payload)
    if with_uid:
        # A descending, sparse UID namespace puts cluster representatives
        # after their earlier copies and exercises int64 values above 2**32.
        uids = (1 << 62) + np.arange(len(rows) - 1, -1, -1, dtype=np.int64) * 131071
        rows = rows.append_column("__dj__uid", pa.array(uids))
    pq.write_table(rows, output, row_group_size=4096)
    return rows.num_rows


def main(args):
    output = args.output
    source = output / "input.parquet"
    output.mkdir(parents=True)
    corpus = args.source
    if corpus is None:
        raw = read_corpora(qqp=args.qqp, gsm8k=args.gsm8k, paws_x=args.paws_x)
        corpus_dir = output / "corpus"
        corpus_dir.mkdir()
        corpus, _ = prepare(corpus_dir, raw, divisor=1)
    row_count = input_for_benchmark(
        corpus, source, args.documents, args.copies, args.with_uid, args.payload_bytes, args.order
    )
    operator = "document_minhash_deduplicator_with_uid" if args.with_uid else "document_minhash_deduplicator"
    checkouts = {"before": args.before}
    if args.after:
        checkouts["after"] = args.after
    isolated_reader_cache = args.use_cache or args.fresh_reader_cache
    report = {
        "operator": operator,
        "input_sha256": digest(source)["sha256"],
        "source_sha256": digest(corpus)["sha256"],
        "documents": args.documents,
        "copies": args.copies,
        "order": args.order,
        "input_rows": row_count,
        "workers": args.workers,
        "trace_budget": args.trace_num,
        "payload_bytes_per_row": args.payload_bytes,
        "use_cache": args.use_cache,
        "isolated_reader_cache": isolated_reader_cache,
        "revisions": {
            arm: subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
    }
    fingerprints = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            job = output / f"pair-{pair}-{arm}"
            result = run(
                checkouts[arm],
                source,
                job,
                args.workers,
                row_count,
                [],
                operator=operator,
                use_cache=args.use_cache,
                trace_num=args.trace_num,
                measure_trace_rss=True,
                cache_directory=job / "reader-cache" if isolated_reader_cache else None,
            )
            lines = (
                (output / f"pair-{pair}-{arm}" / "cli.log").read_text(encoding="utf-8", errors="replace").splitlines()
            )
            cluster_start = datetime.fromisoformat(next(line[:23] for line in lines if "Start clustering for" in line))
            clustered = datetime.fromisoformat(
                next(line[:23] for line in lines if "clusters that includes multiple" in line)
            )
            retained = datetime.fromisoformat(
                next(line[:23] for line in lines if "samples after MinHash dedup." in line)
            )
            result["collision_scan_seconds"] = (clustered - cluster_start).total_seconds()
            result["trace_sampling_and_selection_seconds"] = (retained - clustered).total_seconds()
            seen = result["retained"], result["trace"]
            if fingerprints is None:
                fingerprints = seen
            if seen != fingerprints:
                raise ValueError(f"Retained records or trace differed in {arm}, pair {pair}")
            report["runs"][arm].append(result)
            (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(pair, arm, json.dumps(result), flush=True)
    keys = (
        "seconds",
        "rows_per_second",
        "peak_process_tree_rss_mib",
        "before_clustering_seconds",
        "clustering_and_sampling_seconds",
        "collision_scan_seconds",
        "peak_collision_scan_rss_mib",
        "trace_sampling_and_selection_seconds",
        "trace_and_cleanup_seconds",
        "dataset_export_seconds",
        "peak_trace_rss_mib",
        "after_collision_through_trace_seconds",
    )
    report["medians"] = {
        arm: {key: median(run[key] for run in runs) for key in keys if all(run[key] is not None for run in runs)}
        for arm, runs in report["runs"].items()
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("medians", report["medians"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "before", "after", "qqp", "gsm8k", "paws-x"):
        parser.add_argument(
            f"--{name}", type=lambda value: Path(value).resolve(), required=name in ("output", "before")
        )
    parser.add_argument("--documents", type=int, default=16384)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--with-uid", action="store_true")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--payload-bytes", type=int, default=0)
    parser.add_argument("--order", choices=("adjacent", "separated", "source"), default="adjacent")
    parser.add_argument("--fresh-reader-cache", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--trace-num", type=int, default=10**12)
    args = parser.parse_args()
    if min(args.documents, args.copies, args.workers, args.pairs, args.trace_num) < 1:
        parser.error("Document, copy, worker, pair, and trace counts must be positive")
    if args.payload_bytes < 0:
        parser.error("Payload bytes must be nonnegative")
    if args.order == "source" and args.copies != 1:
        parser.error("Source order requires --copies 1")
    raw_sources = (args.qqp, args.gsm8k, args.paws_x)
    if args.source is None and not all(raw_sources):
        parser.error("Provide --source or the three inputs --qqp, --gsm8k, and --paws-x")
    if args.source is not None and any(raw_sources):
        parser.error("Choose --source or the three raw corpus inputs")
    main(args)
