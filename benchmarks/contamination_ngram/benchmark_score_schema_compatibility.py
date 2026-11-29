"""Measure review of historical Parquet score structs with different field orders."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def normalize(manifests, output):
    entries = []
    for manifest in manifests:
        for entry in json.loads(manifest.read_text(encoding="utf-8"))["shards"]:
            entries.append((manifest.parent / entry["path"], entry))
    canonical = pq.read_schema(entries[0][0])
    rewritten = 0
    receipts = []
    for index, (source, entry) in enumerate(entries):
        if pq.read_metadata(source).num_rows != entry["rows"] or sha256(source) != entry["sha256"]:
            raise ValueError(f"original score shard does not match its receipt: {source}")
        if pq.read_schema(source).equals(canonical, check_metadata=False):
            receipts.append(entry | {"path": source.resolve().as_posix()})
            continue
        target = output.parent / f"normalized-{index:03d}.parquet"
        pq.write_table(pq.read_table(source).cast(canonical), target)
        receipts.append(entry | {"path": target.name, "sha256": sha256(target)})
        rewritten += 1
    output.write_text(json.dumps({"version": 1, "shards": receipts}) + "\n", encoding="utf-8")
    print(f"Rewrote {rewritten} score shards", flush=True)


def evidence_command(reference, manifests, output):
    return [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--shard-manifest",
        *map(str, manifests),
        "--output",
        str(output),
        "--reference",
        str(reference),
        "--budget",
        "319",
        "--candidate-window",
        "2552",
        "--threshold",
        "0.3",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
        "--require-reference-provenance",
    ]


def replay(args):
    args.output.mkdir(parents=True)
    case = args.output / "before-native.parquet"
    command = evidence_command(args.reference, args.manifests, case)
    rejected = subprocess.run(
        command,
        cwd=args.before,
        env=os.environ | {"PYTHONPATH": str(args.before), "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if rejected.returncode != 2 or "schema differs" not in rejected.stderr or case.exists():
        raise RuntimeError(f"unexpected native baseline behavior: {rejected.stderr}")
    expected = pq.read_table(args.expected_queue)
    report = {
        "before": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.before, text=True).strip(),
        "after": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.after, text=True).strip(),
        "input_manifest_sha256": [sha256(manifest) for manifest in args.manifests],
        "input_rows": sum(
            entry["rows"] for manifest in args.manifests for entry in json.loads(manifest.read_text("utf-8"))["shards"]
        ),
        "reference_sha256": sha256(args.reference),
        "legacy_native_rejected_schema": True,
        "expected_queue_rows": expected.num_rows,
        "runs": [],
    }
    for repeat in range(args.repeats):
        directory = args.output / f"pair-{repeat}"
        directory.mkdir()
        order = ["before", "after"] if repeat % 2 == 0 else ["after", "before"]
        row = {"order": order}
        for arm in order:
            checkout = getattr(args, arm)
            env = os.environ | {"PYTHONPATH": str(checkout), "PYTHONUTF8": "1"}
            stages = {}
            output = directory / f"{arm}.parquet"
            if arm == "before":
                normalized = directory / "normalized.json"
                stages["normalize"] = measure_cli(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--normalize",
                        str(normalized),
                        "--manifests",
                        *map(str, args.manifests),
                    ],
                    checkout,
                    env,
                    directory / "normalize.log",
                )
                command = evidence_command(args.reference, [normalized], output)
            else:
                command = [*evidence_command(args.reference, args.manifests, output), "--union-payload-columns"]
            stages["review"] = measure_cli(command, checkout, env, directory / f"{arm}.log")
            if not pq.read_table(output).equals(expected, check_metadata=True):
                raise RuntimeError(f"review queue differs from the native standalone queue: {output}")
            row[arm] = {
                "seconds": sum(stage["seconds"] for stage in stages.values()),
                "peak_process_tree_rss_mib": max(stage["peak_process_tree_rss_mib"] for stage in stages.values()),
                "stages": stages,
            }
        report["runs"].append(row)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{directory.name}: {row['before']['seconds']:.3f} -> {row['after']['seconds']:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "reference", "output", "expected-queue", "normalize"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--manifests", type=lambda path: Path(path).resolve(), nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.normalize:
        normalize(args.manifests, args.normalize)
    elif not all((args.before, args.after, args.reference, args.output, args.expected_queue)) or args.repeats <= 0:
        parser.error("provide before, after, reference, output, expected queue, and a positive repeat count")
    else:
        replay(args)


if __name__ == "__main__":
    main()
