"""Score real input shards and measure strict reference verification through publication."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, run, sha256


def benchmark(args):
    args.output.mkdir(parents=True)
    os.environ.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", HF_DATASETS_OFFLINE="1")
    scoring_options = {"record_reference_provenance": True, "stats_export_columns": ["id", "text"]}
    if args.batch_scoring:
        scoring_options["batch_mode"] = True
    scoring, kept = run(
        args.checkout,
        args.output,
        "bound-scoring",
        args.inputs,
        args.reference,
        args.index_cache,
        [],
        args.workers,
        scored_parquet=True,
        scoring_options=scoring_options,
    )
    environment = os.environ | {"PYTHONPATH": str(args.checkout)}
    scores = pq.read_table(args.output / "bound-scoring" / "scored.parquet")
    start = 0
    batch_args = []
    creation = []
    for index, path in enumerate(args.inputs, 1):
        source_ids = pq.read_table(path, columns=["id"])["id"].to_pylist()
        chunk = scores.slice(start, len(source_ids))
        if chunk["id"].to_pylist() != source_ids:
            raise RuntimeError(f"score order differs from the corresponding input shard: {path}")
        start += len(source_ids)
        shard = args.output / f"score-{index:03d}.parquet"
        manifest = shard.with_suffix(".json")
        pq.write_table(chunk, shard)
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--shards",
            str(shard),
            "--write-shard-manifest",
            str(manifest),
        ]
        creation.append(measure_cli(command, args.checkout, environment, manifest.with_suffix(".log")))
        batch_args.extend(["--cohort-manifests", str(manifest)])
    if start != scores.num_rows:
        raise RuntimeError("unexpected extra scored records")
    verify_command = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        *batch_args,
        "--threshold",
        "0.3",
        "--candidate-window",
        "4096",
        "--budget",
        "319",
        "--require-score-provenance",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
    ]
    report = {
        "checkout": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip(),
        "scored_rows": scores.num_rows,
        "retained_rows": len(kept),
        "input_sha256": [sha256(path) for path in args.inputs],
        "reference_sha256": sha256(args.reference),
        "batch_scoring": args.batch_scoring,
        "index_cache_enabled": args.index_cache is not None,
        "scoring": scoring,
        "manifest_cli_runs": creation,
        "runs": [],
    }
    for index in range(args.repeats):
        root = args.output / f"pair-{index}"
        root.mkdir()
        order = ["baseline", "bound"] if index % 2 == 0 else ["bound", "baseline"]
        trial = {"order": order}
        for arm in order:
            command = [*verify_command, "--reference", str(args.reference), "--output", str(root / arm)]
            if arm == "bound":
                command.append("--require-reference-provenance")
            trial[arm] = measure_cli(command, args.checkout, environment, root / f"{arm}.log")
        for path in sorted((root / "bound").glob("*.parquet")):
            bound = pq.read_table(path)
            baseline = pq.read_table(root / "baseline" / path.name)
            metadata = json.loads(bound.schema.metadata[b"reference_evidence"])
            proof = metadata.pop("score_reference_provenance")
            if len(proof) != 64 or metadata != json.loads(baseline.schema.metadata[b"reference_evidence"]):
                raise RuntimeError(f"evidence metadata differs beyond the binding at {path}")
            if not bound.equals(baseline) or bound.num_rows != 319:
                raise RuntimeError(f"queue differs at {path}")
        trial["queues"] = len(list((root / "bound").glob("*.parquet")))
        if trial["queues"] != len(args.inputs):
            raise RuntimeError("missing cohort queue")
        report["runs"].append(trial)
        print(f"{root.name}: {trial['baseline']['seconds']:.3f} -> {trial['bound']['seconds']:.3f}s", flush=True)
    changed = args.output / "wrong-reference.jsonl"
    changed.write_bytes(args.reference.read_bytes() + b"\n")
    discarded = args.output / "discarded"
    completed = subprocess.run(
        [*verify_command, "--reference", str(changed), "--output", str(discarded), "--require-reference-provenance"],
        cwd=args.checkout,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    error = "reference provenance differs"
    if completed.returncode != 2 or error not in completed.stderr or discarded.exists():
        raise RuntimeError("unexpected outcome for a mismatched reference")
    report["wrong_reference"] = {"error": error, "returncode": completed.returncode, "output_created": False}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--inputs", type=lambda path: Path(path).resolve(), nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-scoring", action="store_true")
    parser.add_argument("--index-cache", type=lambda path: Path(path).resolve())
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
