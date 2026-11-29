"""Compare ranking all retries with skipping verified byte-identical score shards."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def prepare_retries(manifest, directory, copies):
    contents = json.loads(manifest.read_text(encoding="utf-8"))
    directory.mkdir()
    entries = []
    for attempt in range(copies):
        for index, entry in enumerate(contents["shards"]):
            original = (manifest.parent / entry["path"]).resolve()
            target = original
            if attempt:
                target = directory / f"retry-{attempt:03d}-{index:02d}.parquet"
                shutil.copyfile(original, target)
            entries.append(entry | {"path": target.as_posix()})
    manifest_file = directory / "manifest.json"
    manifest_file.write_text(json.dumps({"version": contents["version"], "shards": entries}) + "\n", encoding="utf-8")
    return manifest_file, sum(entry["rows"] for entry in entries), len(contents["shards"])


def review_command(manifest, output, reference):
    module = "contamination_review" if reference is None else "contamination_reference_evidence"
    command = [
        sys.executable,
        "-m",
        f"tools.postprocess.{module}",
        "--shard-manifest",
        str(manifest),
        "--output",
        str(output),
        "--budget",
        "319",
        "--threshold",
        "0.3",
        "--unique-id-key",
        "id",
        "--require-score-provenance",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
    ]
    if reference is not None:
        command += ["--reference", str(reference), "--candidate-window", "2552", "--require-reference-provenance"]
    return command


def benchmark(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "checkouts": {
            key: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for key, path in checkouts.items()
        },
        "source_manifest_sha256": sha256(args.manifest),
        "budget": 319,
        "reference_sha256": sha256(args.reference) if args.reference else None,
        "runs": [],
    }
    expected = None
    for copies in sorted(set(args.copies)):
        group = args.output / f"copies-{copies}"
        manifest, rows, distinct_shards = prepare_retries(args.manifest, group, copies)
        for index in range(args.repeats):
            trial = group / f"pair-{index}"
            trial.mkdir()
            order = list(checkouts) if index % 2 == 0 else list(reversed(checkouts))
            result = {"copies": copies, "rows": rows, "files": copies * distinct_shards, "order": order}
            for arm in order:
                checkout = checkouts[arm]
                env = os.environ | {"PYTHONPATH": str(checkout), "PYTHONUTF8": "1"}
                output = trial / f"{arm}.parquet"
                result[arm] = measure_cli(
                    review_command(manifest, output, args.reference), checkout, env, trial / f"{arm}.log"
                )
                queue = pq.read_table(output)
                if expected is None:
                    expected = queue
                if queue.num_rows != 319 or not expected.equals(queue, check_metadata=True):
                    raise RuntimeError(f"queue differs in {trial.name} ({arm})")
                result[arm]["queue_sha256"] = sha256(output)
            report["runs"].append(result)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                f"{copies} copies, pair-{index}: {result['before']['seconds']:.3f} -> {result['after']['seconds']:.3f}s",
                flush=True,
            )

    manifest, _, _ = prepare_retries(args.manifest, args.output / "fault", 2)
    entries = json.loads(manifest.read_text(encoding="utf-8"))["shards"]
    # Replace the last retry with a different real scored file and retain its old receipt.
    shutil.copyfile(entries[0]["path"], entries[-1]["path"])
    output = args.output / "fault" / "existing.parquet"
    pq.write_table(expected, output)
    previous = sha256(output)
    completed = subprocess.run(
        review_command(manifest, output, args.reference),
        cwd=args.after,
        env=os.environ | {"PYTHONPATH": str(args.after), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 2 or "does not match manifest" not in completed.stderr or sha256(output) != previous:
        raise RuntimeError("review did not reject an altered retry without replacing the prior queue")
    report["invalid_retry"] = {"rejected": True, "preserved_queue_sha256": previous}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument(
        "--reference", type=lambda path: Path(path).resolve(), help="Also require a bound evidence review"
    )
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 2, 16, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0 or any(copies <= 0 for copies in args.copies):
        parser.error("copies and repeats must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
