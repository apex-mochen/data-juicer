"""Measure version-bound receipt reuse for independent, overlapping score cohorts."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_cohort_manifests import prepare_cohorts
from benchmark_ngram_cli import measure_cli, sha256


def cohort_args(cohorts):
    return [arg for manifests in cohorts for arg in ("--cohort-manifests", *map(str, manifests))]


def count_inputs(cohorts):
    physical = {}
    appearances = rows = bytes_read = 0
    for manifests in cohorts:
        for manifest in manifests:
            for entry in json.loads(manifest.read_bytes())["shards"]:
                shard = (manifest.parent / entry["path"]).resolve()
                size = physical.get(shard)
                if size is None:
                    size = physical[shard] = shard.stat().st_size
                appearances += 1
                rows += entry["rows"]
                bytes_read += size
    return {
        "cohort_rows": rows,
        "shard_appearances": appearances,
        "distinct_shards": len(physical),
        "bytes_to_hash_without_reuse": bytes_read,
        "bytes_to_hash_with_reuse": sum(physical.values()),
    }


def replay(args):
    args.output.mkdir(parents=True)
    manifests, _, _ = prepare_cohorts(args.manifest, args.output / "inputs")
    if len(manifests) < 3:
        raise ValueError("provide at least three native score shards")
    overlapping = [[path for path in manifests if path != omitted] for omitted in manifests]
    scaled = [[args.shared_manifest, path] for path in manifests]
    checkouts = {"before": args.before, "after": args.after}
    environment = os.environ | {"PYTHONUTF8": "1"}
    common = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--reference",
        str(args.reference),
        "--budget",
        "319",
        "--candidate-window",
        "4096",
        "--threshold",
        "0.3",
        "--require-reference-provenance",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
    ]
    result = {
        "checkouts": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in checkouts.items()
        },
        "source_manifest_sha256": sha256(args.manifest),
        "shared_manifest_sha256": sha256(args.shared_manifest),
        "reference_sha256": sha256(args.reference),
        "python": sys.version.split()[0],
        "pyarrow": pa.__version__,
        "review_budget_per_cohort": 319,
        "cases": {},
    }
    for name, cohorts in (("native-rolling", overlapping), ("scaled-with-common-pool", scaled)):
        runs = []
        for trial in range(args.repeats):
            order = ("before", "after") if trial % 2 == 0 else ("after", "before")
            run = {"order": order}
            outputs = {}
            for arm in order:
                checkout = checkouts[arm]
                output = args.output / f"{name}-{trial}-{arm}"
                outputs[arm] = output
                command = [*common, *cohort_args(cohorts), "--output", str(output)]
                run[arm] = measure_cli(
                    command, checkout, environment | {"PYTHONPATH": str(checkout)}, output.with_suffix(".log")
                )
            for index in range(1, len(cohorts) + 1):
                filename = f"cohort-{index:03d}.parquet"
                expected = pq.read_table(outputs["before"] / filename)
                actual = pq.read_table(outputs["after"] / filename)
                assert len(actual) == 319 and actual.equals(expected, check_metadata=True)
                certificate = json.loads(actual.schema.metadata[b"reference_evidence"])
                assert certificate["certified_against_tail"] and "score_reference_provenance" in certificate
            runs.append(run)
        counts = count_inputs(cohorts)
        if args.reuse_receipts_in_control:
            counts.pop("bytes_to_hash_without_reuse")
            counts["bytes_hashed_per_arm"] = counts.pop("bytes_to_hash_with_reuse")
        medians = {arm: median(run[arm]["seconds"] for run in runs) for arm in checkouts}
        result["cases"][name] = counts | {
            "cohorts": len(cohorts),
            "runs": runs,
            "median_seconds": medians,
            "all_certified_queues_equal": True,
        }
        print(name, medians, flush=True)

    bad = json.loads(manifests[0].read_bytes())
    bad["shards"][0]["sha256"] = "0" * 64
    shard = (manifests[0].parent / bad["shards"][0]["path"]).resolve()
    bad["shards"][0]["path"] = shard.as_posix()
    wrong = args.output / "conflicting-receipt.json"
    wrong.write_text(json.dumps(bad), encoding="utf-8")
    output = args.output / "conflicting-output"
    failed = subprocess.run(
        [*common, *cohort_args([overlapping[1], [wrong]]), "--output", str(output)],
        cwd=args.after,
        env=environment | {"PYTHONPATH": str(args.after)},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    reason = "scored shard does not match manifest row count or SHA-256"
    assert failed.returncode == 2 and reason in failed.stderr and not output.exists()
    result["conflicting_receipt"] = {"reason": reason, "returncode": failed.returncode, "output_created": False}
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "manifest", "shared-manifest", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reuse-receipts-in-control", action="store_true")
    replay(parser.parse_args())
