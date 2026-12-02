"""Check the interaction between bounded character shingles and normalized signature reuse."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq


FIXTURE_SHA256 = "9896f3d2e85d290f8a81a7409c545bd6aa6cff41ca6a8cf116437805fc8e519d"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixtures(path, output):
    if fingerprint(path) != FIXTURE_SHA256:
        raise ValueError("Expected the mixed multilingual fixture documented in the benchmark")
    data = pq.read_table(path)
    rows = data.to_pylist()
    wanted = []
    for length in (2097152, 131081, 131082):
        texts = [row for row in rows if len(row["text"]) == length and row["domain"] == "seeded-mixed-fixture"]
        wanted.append(next(row for row in texts if row["text"].isascii()))
        if length != 2097152:
            wanted.append(next(row for row in texts if not row["text"].isascii()))
    for domain in ("gsm8k", "paws-x-zh", "qqp"):
        seen = set()
        for row in rows:
            if row["domain"] == domain and row["text"].lower() not in seen:
                wanted.append(row)
                seen.add(row["text"].lower())
                if len(seen) == 48:
                    break
    # This changes the normalized length and exercises a Unicode case mapping
    # with more than one code point. Keep the attachment for full-row parity.
    probe = wanted[0].copy()
    probe.update(id="unicode-case", text="İSTANBUL " + wanted[3]["text"][:32768])
    wanted.insert(1, probe)
    outputs = {}
    for name in ("sparse", "adjacent"):
        source, oracle, seen = [], [], set()
        for i, original in enumerate(wanted):
            copies = (4 if i != 0 else 2) if name == "adjacent" else (2 if i in (1, 4, 23) else 1)
            for j in range(copies):
                row = original.copy()
                if j:
                    row["id"] = row["id"] + f"-copy-{j}"
                    # Use exactly the normalizer's canonical string for the
                    # second occurrence, retaining distinct IDs and payloads.
                    if j == 1:
                        row["text"] = row["text"].lower()
                    row["attachment"] = f"attachment-for-copy-{i}-{j}"
                key = row["text"].lower()
                if key not in seen:
                    oracle.append(row)
                    seen.add(key)
                source.append(row)
        folder = output / name
        folder.mkdir()
        table = pa.Table.from_pylist(source, schema=data.schema)
        table = table.append_column("__dj__uid", pa.array(range(len(source)), type=pa.int64()))
        pq.write_table(table, folder / "input.parquet", row_group_size=256)
        with (folder / "expected.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in oracle:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
        outputs[name] = {"rows": len(source), "unique": len(oracle), "parquet_sha256": fingerprint(folder / "input.parquet")}
    return outputs


def git(checkout, *command):
    return subprocess.check_output(["git", "-C", str(checkout), *command], text=True).strip()


def main(args):
    sys.path.insert(0, str(args.driver_dir.resolve()))
    from benchmark_ray_permutation import digest, run

    output = args.output.resolve()
    output.mkdir(parents=True)
    inputs = fixtures(args.fixture, output)
    arms = dict(zip(("main", "bounded", "reuse", "both"), map(Path.resolve, args.checkouts)))
    settings = SimpleNamespace(
        clean_html=False, profile_session=True, profile_cpu_batches=True, union_find_actors=2,
        object_store_mib=128, extra_pythonpath=list(map(Path.resolve, args.extra_pythonpath)),
        read_blocks=1,
    )
    report = {
        "revisions": {name: git(path, "rev-parse", "HEAD") for name, path in arms.items()},
        "trees": {name: git(path, "rev-parse", "HEAD^{tree}") for name, path in arms.items()},
        "operator_sha256": {name: fingerprint(path / "data_juicer/ops/deduplicator/ray_bts_minhash_deduplicator.py") for name, path in arms.items()},
        "driver_sha256": fingerprint(args.driver_dir / "benchmark_ray_permutation.py"),
        "parameters": {"logical_cpus": 4, "actors": 2, "read_blocks": 1, "window": 10,
                       "permutations": 128, "jaccard": 0.7, "object_store_mib": 128},
        "source_fixture_sha256": FIXTURE_SHA256,
        "packages": {name: importlib.metadata.version(name) for name in ("ray", "pyarrow", "datasets", "numpy", "psutil")},
        "inputs": inputs, "runs": [],
    }
    for i in range(args.rounds):
        order = list(arms)
        if i % 2:
            order.reverse()
        for cohort in (("sparse", "adjacent") if i % 2 == 0 else ("adjacent", "sparse")):
            source = output / cohort
            oracle = digest(source / "expected.jsonl")
            for name in order:
                folder = source / f"r{i}-{name}"
                folder.mkdir()
                print(f"Starting {cohort} round {i + 1} {name}", flush=True)
                measured = run(settings, arms[name], source / "input.parquet", folder / "retained.jsonl")
                if measured["output"] != oracle:
                    raise RuntimeError(f"Output differs from first normalized-text occurrence oracle: {folder}")
                report["runs"].append({"cohort": cohort, "round": i + 1, "arm": name, **measured})
                (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"Verified {measured['output']['lines']} rows in {measured['seconds']:.3f}s", flush=True)
    report["medians"] = {}
    for cohort in inputs:
        report["medians"][cohort] = {}
        for name in arms:
            runs = [r for r in report["runs"] if r["arm"] == name and r["cohort"] == cohort]
            report["medians"][cohort][name] = {
                "rows_per_second": median(inputs[cohort]["rows"] / r["seconds"] for r in runs),
                **{field: median(r[field] for r in runs) for field in ("seconds", "minhash_seconds", "merge_seconds", "filter_consumption_seconds", "peak_rss_mib")},
            }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--driver-dir", required=True, type=Path)
    parser.add_argument("--checkouts", nargs=4, required=True, type=Path, metavar=("MAIN", "BOUNDED", "REUSE", "BOTH"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    main(args)
