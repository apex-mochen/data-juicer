"""Replay independent strict cohort commands with empty and populated evidence caches."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_cohort_manifests import prepare_cohorts
from benchmark_ngram_cli import measure_cli, sha256
from benchmark_overlapping_cohort_receipts import cohort_args


def cache_rows(path):
    with closing(sqlite3.connect(path)) as database:
        return database.execute("SELECT count(*) FROM evidence_cache_v1").fetchone()[0]


def replay(args):
    args.output.mkdir(parents=True)
    manifests, _, _ = prepare_cohorts(args.manifest, args.output / "inputs")
    cohorts_by_case = {
        "native-rolling": [[path for path in manifests if path != omitted] for omitted in manifests],
        "scaled-with-common-pool": [[args.shared_manifest, path] for path in manifests],
    }
    base = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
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
    environment = os.environ | {"PYTHONUTF8": "1"}
    checkouts = {"before": args.before, "after": args.after}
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
    for name, cohorts in cohorts_by_case.items():
        runs = []
        for trial in range(args.repeats):
            folder = args.output / f"{name}-{trial}"
            folder.mkdir()
            cache = folder / "evidence.sqlite3"
            order = ("control", "cold", "warm") if trial % 2 == 0 else ("cold", "warm", "control")
            run = {"order": order}
            for mode in order:
                checkout = args.before if mode == "control" else args.after
                flags = [] if mode == "control" else ["--reference-evidence-cache", str(cache)]
                command = [
                    *base,
                    "--reference",
                    str(args.reference),
                    *cohort_args(cohorts),
                    "--output",
                    str(folder / mode),
                    *flags,
                ]
                run[mode] = measure_cli(
                    command, checkout, environment | {"PYTHONPATH": str(checkout)}, folder / f"{mode}.log"
                )
                if mode in {"cold", "warm"}:
                    run[mode]["cache_rows"] = cache_rows(cache)
            assert run["cold"]["cache_rows"] > 0 and run["cold"]["cache_rows"] == run["warm"]["cache_rows"]
            for index in range(1, len(cohorts) + 1):
                filename = f"cohort-{index:03d}.parquet"
                control = pq.read_table(folder / "control" / filename)
                assert len(control) == 319
                for mode in ("cold", "warm"):
                    current = pq.read_table(folder / mode / filename)
                    assert current.equals(control, check_metadata=True)
                    certificate = json.loads(current.schema.metadata[b"reference_evidence"])
                    assert certificate["certified_against_tail"] and "score_reference_provenance" in certificate
            runs.append(run)
        medians = {mode: median(run[mode]["seconds"] for run in runs) for mode in ("control", "cold", "warm")}
        result["cases"][name] = {"median_seconds": medians, "runs": runs, "all_certified_queues_equal": True}
        print(name, medians, flush=True)

    changed = args.output / "changed-reference.jsonl"
    with changed.open("wb") as stream:
        stream.write(args.reference.read_bytes())
        stream.write(b'\n{"text":"changed reference snapshot"}\n')
    output = args.output / "changed-reference-output"
    cache = args.output / "native-rolling-0" / "evidence.sqlite3"
    completed = subprocess.run(
        [
            *base,
            "--reference",
            str(changed),
            *cohort_args(cohorts_by_case["native-rolling"]),
            "--reference-evidence-cache",
            str(cache),
            "--output",
            str(output),
        ],
        cwd=args.after,
        env=environment | {"PYTHONPATH": str(args.after)},
        capture_output=True,
        encoding="utf-8",
    )
    reason = "reference provenance differs"
    assert completed.returncode == 2 and reason in completed.stderr and not output.exists()
    result["changed_reference"] = {"reason": reason, "returncode": completed.returncode, "output_created": False}
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "manifest", "shared-manifest", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    replay(parser.parse_args())
