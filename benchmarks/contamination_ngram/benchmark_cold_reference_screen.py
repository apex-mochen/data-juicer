"""Compare fresh certified review CLI runs on two exact upstream PR revisions."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def main(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    results = {
        "checkouts": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in checkouts.items()
        },
        "reference_sha256": sha256(args.reference),
        "python": sys.version.split()[0],
        "pyarrow": pa.__version__,
        "budget": 319,
        "all_payload": args.all_payload,
        "cases": [],
    }
    for case, manifest in enumerate(args.manifests, start=1):
        folder = args.output / f"input-{case:02d}"
        folder.mkdir()
        rows = sum(entry["rows"] for entry in json.loads(manifest.read_bytes())["shards"])
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_reference_evidence",
            "--reference",
            str(args.reference),
            "--shard-manifest",
            str(manifest),
            "--candidate-window",
            "4096",
            "--budget",
            "319",
            "--threshold",
            "0.3",
            "--require-score-provenance",
            "--unique-id-key",
            "id",
        ]
        if not args.all_payload:
            command.extend(["--payload-column", "id", "--payload-column", "text"])
        runs = []
        expected = None
        for number in range(args.repeats):
            order = ("before", "after") if number % 2 == 0 else ("after", "before")
            run = {"order": order}
            for arm in order:
                checkout = checkouts[arm]
                output = folder / f"{arm}-{number}.parquet"
                run[arm] = measure_cli(
                    [*command, "--output", str(output)],
                    checkout,
                    os.environ | {"PYTHONPATH": str(checkout), "PYTHONUTF8": "1"},
                    output.with_suffix(".log"),
                )
                table = pq.read_table(output)
                proof = json.loads(table.schema.metadata[b"reference_evidence"])
                assert len(table) == 319 and proof["certified_against_tail"]
                if expected is None:
                    expected = table
                assert table.equals(expected, check_metadata=True)
            runs.append(run)
        times = {arm: median(run[arm]["seconds"] for run in runs) for arm in checkouts}
        results["cases"].append(
            {
                "manifest_sha256": sha256(manifest),
                "scored_rows": rows,
                "median_seconds": times,
                "all_certified_queues_equal": True,
                "runs": runs,
            }
        )
        print(f"{rows} rows", times, flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "reference", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--manifests", nargs="+", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--all-payload", action="store_true", help="Retain every scored payload column")
    main(parser.parse_args())
