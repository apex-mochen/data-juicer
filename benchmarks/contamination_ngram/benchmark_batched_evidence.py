"""Compare separate signed review shortlists with a single reference-evidence scan."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def full_evidence_queues(scored_shards, full_evidence, budget):
    rows = pq.read_table(full_evidence).to_pylist()
    queues = []
    for shard in scored_shards:
        ids = set(pq.read_table(shard, columns=["id"])["id"].to_pylist())
        matching = [row for row in rows if row["id"] in ids]
        ranked = sorted(
            matching,
            key=lambda row: (
                row["reference_evidence"]["overlap_ratio"],
                row["reference_evidence"]["matching_ngram_count"],
            ),
            reverse=True,
        )
        queues.append(ranked[:budget])
    return queues


def replay(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["shards"]
    if max(args.queue_counts) > len(entries):
        raise ValueError("each independent shortlist requires one native score shard")
    args.output.mkdir(parents=True)
    environment = os.environ | {"PYTHONPATH": str(args.checkout), "PYTHONUTF8": "1"}
    shortlists = []
    scored_shards = []
    for number, entry in enumerate(entries[: max(args.queue_counts)]):
        scored = args.manifest.parent / entry["path"]
        if sha256(scored) != entry["sha256"] or pq.read_metadata(scored).num_rows != entry["rows"]:
            raise ValueError(f"score manifest mismatch for {scored}")
        scored_shards.append(scored)
        shortlist = args.output / f"shortlist-{number}.parquet"
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--shards",
            str(scored),
            "--budget",
            str(args.candidate_window + 1),
            "--threshold",
            "0.3",
            "--require-score-provenance",
            "--unique-id-key",
            "id",
            "--payload-column",
            "id",
            "--payload-column",
            "text",
            "--output",
            str(shortlist),
        ]
        measure_cli(command, args.checkout, environment, shortlist.with_suffix(".log"))
        if pq.read_metadata(shortlist).num_rows != args.candidate_window + 1:
            raise ValueError(f"shortlist {number} needs a withheld boundary")
        shortlists.append(shortlist)
    oracle = full_evidence_queues(scored_shards, args.full_evidence, args.budget) if args.full_evidence else None

    review_command = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--reference",
        str(args.reference),
        "--budget",
        str(args.budget),
        "--certify-tail",
    ]
    results = {
        "checkout": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip(),
        "manifest_sha256": sha256(args.manifest),
        "reference_sha256": sha256(args.reference),
        "candidate_window": args.candidate_window,
        "budget_per_queue": args.budget,
        "shortlist_digests": [sha256(path) for path in shortlists],
        "full_evidence_sha256": sha256(args.full_evidence) if args.full_evidence else None,
        "full_evidence_verified_queues": 0,
        "runs": [],
    }
    for queues in args.queue_counts:
        inputs = shortlists[:queues]
        for repeat in range(args.repeats):
            run = args.output / f"queues-{queues}-pair-{repeat}"
            run.mkdir()
            order = ["separate", "batch"] if repeat % 2 == 0 else ["batch", "separate"]
            record = {"queues": queues, "source_rows": sum(entry["rows"] for entry in entries[:queues]), "order": order}
            for arm in order:
                output = run / arm
                if arm == "separate":
                    output.mkdir()
                    measurements = [
                        measure_cli(
                            [*review_command, "--candidates", str(source), "--output", str(output / source.name)],
                            args.checkout,
                            environment,
                            (output / source.name).with_suffix(".log"),
                        )
                        for source in inputs
                    ]
                else:
                    measurements = [
                        measure_cli(
                            [*review_command, "--batch-candidates", *map(str, inputs), "--output", str(output)],
                            args.checkout,
                            environment,
                            run / "batch.log",
                        )
                    ]
                record[arm] = {
                    "seconds": sum(entry["seconds"] for entry in measurements),
                    "peak_process_tree_rss_mib": max(entry["peak_process_tree_rss_mib"] for entry in measurements),
                    "cli_processes": measurements,
                }
            certified = []
            for index, source in enumerate(inputs):
                expected = pq.read_table(run / "separate" / source.name)
                actual = pq.read_table(run / "batch" / source.name)
                if not expected.equals(actual, check_metadata=True) or actual.num_rows != args.budget:
                    raise RuntimeError(f"review parity failed in {run.name} for {source.name}")
                if oracle is not None and actual.to_pylist() != oracle[index]:
                    raise RuntimeError(f"full evidence differs in {run.name} for {source.name}")
                proof = json.loads(actual.schema.metadata[b"reference_evidence"])
                certified.append(proof["certified_candidate_window"])
            record["certified_candidate_prefixes"] = certified
            if oracle is not None:
                results["full_evidence_verified_queues"] += queues
            results["runs"].append(record)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"{run.name}: {record['separate']['seconds']:.3f}s -> {record['batch']['seconds']:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "manifest", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--candidate-window", type=int, default=4096)
    parser.add_argument("--full-evidence", type=Path, help="Prior evidence for every eligible row, in pooled order")
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--queue-counts", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    replay(parser.parse_args())


if __name__ == "__main__":
    main()
