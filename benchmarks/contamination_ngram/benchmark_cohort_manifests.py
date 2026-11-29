"""Compare independent and shared evidence review directly from signed score manifests."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_batched_evidence import full_evidence_queues
from benchmark_ngram_cli import measure_cli, sha256


def prepare_cohorts(manifest, directory):
    directory.mkdir()
    source = json.loads(manifest.read_text(encoding="utf-8"))
    manifests, shards, row_counts = [], [], []
    for index, entry in enumerate(source["shards"], 1):
        path = (manifest.parent / entry["path"]).resolve()
        sheet = directory / f"cohort-{index:03d}.json"
        sheet.write_text(
            json.dumps({"version": source["version"], "shards": [entry | {"path": path.as_posix()}]}) + "\n",
            encoding="utf-8",
        )
        manifests.append(sheet)
        shards.append(path)
        row_counts.append(entry["rows"])
    return manifests, shards, row_counts


def verify_late_manifest_failure(manifests, common, checkout, environment, directory):
    bad_manifest = directory / "bad-last-cohort.json"
    changed = json.loads(manifests[-1].read_text(encoding="utf-8"))
    changed["shards"][0]["sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(changed) + "\n", encoding="utf-8")
    output = directory / "invalid-cohorts"
    cohort_args = [arg for manifest in [*manifests[:-1], bad_manifest] for arg in ("--cohort-manifests", str(manifest))]
    completed = subprocess.run(
        [*common, *cohort_args, "--output", str(output)],
        cwd=checkout,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    reason = "scored shard does not match manifest row count or SHA-256"
    if completed.returncode != 2 or reason not in completed.stderr or output.exists():
        raise RuntimeError("a bad last manifest must fail before publishing any cohort")
    return {"cohorts": len(manifests), "returncode": completed.returncode, "error": reason, "output_created": False}


def benchmark(args):
    args.output.mkdir(parents=True)
    manifests, shards, row_counts = prepare_cohorts(args.manifest, args.output / "inputs")
    if max(args.cohort_counts) > len(manifests):
        raise ValueError("each cohort needs one native score shard")
    oracle = full_evidence_queues(shards, args.full_evidence, args.budget)
    environment = os.environ | {"PYTHONPATH": str(args.checkout), "PYTHONUTF8": "1"}
    common = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--reference",
        str(args.reference),
        "--budget",
        str(args.budget),
        "--candidate-window",
        str(args.candidate_window),
        "--threshold",
        "0.3",
        "--require-score-provenance",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
    ]
    results = {
        "checkout": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True).strip(),
        "score_manifest_sha256": sha256(args.manifest),
        "full_evidence_sha256": sha256(args.full_evidence),
        "reference_sha256": sha256(args.reference),
        "candidate_window": args.candidate_window,
        "budget": args.budget,
        "runs": [],
    }

    for count in args.cohort_counts:
        for repeat in range(args.repeats):
            run = args.output / f"cohorts-{count}-pair-{repeat}"
            run.mkdir()
            order = ["separate", "shared"] if repeat % 2 == 0 else ["shared", "separate"]
            trial = {"cohorts": count, "input_rows": sum(row_counts[:count]), "order": order}
            for arm in order:
                output = run / arm
                if arm == "separate":
                    output.mkdir()
                    metrics = [
                        measure_cli(
                            [
                                *common,
                                "--shard-manifest",
                                str(manifest),
                                "--output",
                                str(output / (manifest.stem + ".parquet")),
                            ],
                            args.checkout,
                            environment,
                            output / (manifest.stem + ".log"),
                        )
                        for manifest in manifests[:count]
                    ]
                else:
                    cohort_args = [
                        arg for manifest in manifests[:count] for arg in ("--cohort-manifests", str(manifest))
                    ]
                    metrics = [
                        measure_cli(
                            [*common, *cohort_args, "--output", str(output)],
                            args.checkout,
                            environment,
                            run / "shared.log",
                        )
                    ]
                trial[arm] = {
                    "seconds": sum(record["seconds"] for record in metrics),
                    "peak_process_tree_rss_mib": max(record["peak_process_tree_rss_mib"] for record in metrics),
                    "cli_runs": metrics,
                }
            proof_windows = []
            for index, manifest in enumerate(manifests[:count]):
                name = manifest.stem + ".parquet"
                control = pq.read_table(run / "separate" / name)
                shared = pq.read_table(run / "shared" / name)
                if not shared.equals(control, check_metadata=True) or shared.to_pylist() != oracle[index]:
                    raise RuntimeError(f"cohort output differs in {run.name} for {name}")
                proof_windows.append(
                    json.loads(shared.schema.metadata[b"reference_evidence"])["certified_candidate_window"]
                )
            trial["certified_prefixes"] = proof_windows
            results["runs"].append(trial)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"{run.name}: {trial['separate']['seconds']:.3f} -> {trial['shared']['seconds']:.3f}s", flush=True)
    results["late_manifest_failure"] = verify_late_manifest_failure(
        manifests[: max(args.cohort_counts)], common, args.checkout, environment, args.output
    )
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "manifest", "reference", "full-evidence", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--cohort-counts", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--candidate-window", type=int, default=4096)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if any(count <= 0 for count in args.cohort_counts) or args.repeats <= 0:
        parser.error("cohort counts and repeats must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
