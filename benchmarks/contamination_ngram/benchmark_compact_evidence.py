"""Measure exact reference evidence with compact postings on the same review batches."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow.compute as pc
import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def prepare_full_cohorts(manifest, evidence, root):
    root.mkdir()
    candidates = evidence.drop_columns(["reference_evidence"]).replace_schema_metadata(None)
    paths = []
    for entry in json.loads(manifest.read_text(encoding="utf-8"))["shards"]:
        scored = manifest.parent / entry["path"]
        identities = pq.read_table(scored, columns=["id"])["id"]
        if sha256(scored) != entry["sha256"] or len(identities) != entry["rows"]:
            raise ValueError(f"source score shard differs from its manifest: {scored}")
        split = len(identities) // 2
        for ids in (identities.slice(0, split), identities.slice(split)):
            subset = candidates.filter(pc.is_in(candidates["id"], value_set=ids.combine_chunks()))
            path = root / f"cohort-{len(paths)}.parquet"
            pq.write_table(subset, path)
            paths.append(path)
    if sum(pq.read_metadata(path).num_rows for path in paths) != evidence.num_rows:
        raise ValueError("full evidence rows do not partition across the signed shards")
    return paths


def oracle_for(inputs, evidence, budget):
    rows = {row["id"]: row for row in evidence.to_pylist()}
    expected = []
    for path in inputs:
        identities = pq.read_table(path, columns=["id"])["id"].to_pylist()
        ranked = sorted(
            (rows[identity] for identity in identities),
            key=lambda row: (
                row["reference_evidence"]["overlap_ratio"],
                row["reference_evidence"]["matching_ngram_count"],
            ),
            reverse=True,
        )
        expected.append(ranked[:budget])
    return expected


def replay_under_commit_limit(args, checkouts, inputs, expected):
    cap = args.windows_commit_cap_mib
    launcher = Path(__file__).with_name("run_with_windows_commit_limit.py")
    runs = []
    for repeat in range(2):
        order = list(checkouts) if repeat == 0 else list(reversed(checkouts))
        for arm in order:
            checkout = checkouts[arm]
            output = args.output / f"commit-limit-{arm}-{repeat}"
            command = [
                sys.executable,
                str(launcher),
                str(cap),
                "tools.postprocess.contamination_reference_evidence",
                "--batch-candidates",
                *map(str, inputs),
                "--reference",
                str(args.reference),
                "--output",
                str(output),
                "--budget",
                str(args.budget),
            ]
            env = os.environ | {
                "PYTHONPATH": str(checkout),
                "PYTHONUTF8": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            start = perf_counter()
            completed = subprocess.run(
                command,
                cwd=checkout,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
            )
            seconds = perf_counter() - start
            output.with_suffix(".log").write_text(completed.stdout, encoding="utf-8")
            peak = re.search(r"Peak process commit: ([0-9.]+) MiB", completed.stdout)
            if peak is None or f"Applied {cap} MiB process commit limit" not in completed.stdout:
                raise RuntimeError(f"memory limit was not verified for {arm}, see {output.with_suffix('.log')}")
            if completed.returncode == 0:
                for path, oracle in zip(inputs, expected, strict=True):
                    if pq.read_table(output / path.name).to_pylist() != oracle:
                        raise RuntimeError(f"capped review differs for {path.name}")
            elif output.exists():
                raise RuntimeError(f"failed run published a directory: {output}")
            runs.append(
                {
                    "repeat": repeat,
                    "variant": arm,
                    "exit_code": completed.returncode,
                    "seconds": seconds,
                    "peak_process_commit_mib": float(peak.group(1)),
                    "published_queues": len(list(output.glob("*.parquet"))),
                    "memory_error": "MemoryError" in completed.stdout,
                }
            )
    return {"limit_mib": cap, "native_threads": 1, "runs": runs}


def replay(args):
    args.output.mkdir(parents=True)
    evidence = pq.read_table(args.full_evidence)
    proof = json.loads(evidence.schema.metadata[b"reference_evidence"])
    if sha256(args.reference) != proof["sha256"]:
        raise ValueError("full evidence uses a different reference")
    four = sorted(args.prepared_run.glob("shortlist-*.parquet"))
    if len(four) != 4:
        raise ValueError("expected the four native candidate shortlists from the signed review replay")
    eight = prepare_full_cohorts(args.manifest, evidence, args.output / "cohorts")
    if len(eight) != 8:
        raise ValueError("expected eight full review cohorts")
    checkouts = {"before": args.before, "compact": args.after}
    report = {
        "checkouts": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in checkouts.items()
        },
        "input_manifest_sha256": sha256(args.manifest),
        "full_evidence_sha256": sha256(args.full_evidence),
        "reference_sha256": proof["sha256"],
        "budget": args.budget,
        "runs": [],
    }
    for workload, inputs, certify in (("one", four[:1], True), ("four", four, True), ("eight_full", eight, False)):
        expected = oracle_for(inputs, evidence, args.budget)
        for repeat in range(args.repeats):
            run = args.output / f"{workload}-{repeat}"
            run.mkdir()
            order = list(checkouts) if repeat % 2 == 0 else list(reversed(checkouts))
            record = {
                "workload": workload,
                "candidate_rows": sum(pq.read_metadata(path).num_rows for path in inputs),
                "order": order,
            }
            for arm in order:
                checkout = checkouts[arm]
                output = run / arm
                command = [
                    sys.executable,
                    "-m",
                    "tools.postprocess.contamination_reference_evidence",
                    "--batch-candidates",
                    *map(str, inputs),
                    "--reference",
                    str(args.reference),
                    "--output",
                    str(output),
                    "--budget",
                    str(args.budget),
                ]
                if certify:
                    command.append("--certify-tail")
                env = os.environ | {"PYTHONPATH": str(checkout), "PYTHONUTF8": "1"}
                record[arm] = measure_cli(command, checkout, env, run / f"{arm}.log")
            for source, oracle in zip(inputs, expected, strict=True):
                control = pq.read_table(run / "before" / source.name)
                compact = pq.read_table(run / "compact" / source.name)
                if not compact.equals(control, check_metadata=True) or compact.to_pylist() != oracle:
                    raise RuntimeError(f"evidence parity failed in {run.name} for {source.name}")
            record["verified_queues"] = len(inputs)
            report["runs"].append(record)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                f"{run.name}: {record['before']['seconds']:.3f} -> {record['compact']['seconds']:.3f}s, "
                f"{record['before']['peak_process_tree_rss_mib']:.1f} -> "
                f"{record['compact']['peak_process_tree_rss_mib']:.1f} MiB",
                flush=True,
            )
    if args.windows_commit_cap_mib is not None:
        report["eight_full_commit_limit"] = replay_under_commit_limit(
            args, checkouts, eight, oracle_for(eight, evidence, args.budget)
        )
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "prepared-run", "manifest", "reference", "full-evidence", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--windows-commit-cap-mib", type=int)
    args = parser.parse_args()
    if args.windows_commit_cap_mib is not None and (sys.platform != "win32" or args.windows_commit_cap_mib <= 0):
        parser.error("--windows-commit-cap-mib requires Windows and a positive value")
    replay(args)


if __name__ == "__main__":
    main()
