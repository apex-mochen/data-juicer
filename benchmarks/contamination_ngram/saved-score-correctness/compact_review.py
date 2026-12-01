"""Compare the review CLI and an independent full sort on compact Parquet scores."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq


STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"
THRESHOLD = math.nextafter(0.5, 0.0)


def compact_type(dtype, name, compact):
    if pa.types.is_struct(dtype):
        return pa.struct([field.with_type(compact_type(field.type, field.name, compact)) for field in dtype])
    return compact if name in (RATIO, "ratio") else dtype


def run_cli(tree, *args):
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "tools.postprocess.contamination_review", *map(str, args)],
        cwd=tree,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(tree)},
    )
    return proc, time.perf_counter() - start


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def reference_queue(table):
    rows = table.to_pylist()
    flagged = [i for i, row in enumerate(rows) if row[STATS][RATIO] > THRESHOLD]

    def overall(i):
        return -rows[i][STATS][RATIO], -rows[i][STATS][COUNT], i

    def suite(i):
        score = rows[i][STATS]["contamination_breakdown"]["suites"]["gsm8k"]
        return -score["ratio"], -score["ngram_count"], i

    selected = {}
    for i in sorted((i for i in flagged if -suite(i)[0] > THRESHOLD), key=suite):
        selected.setdefault(rows[i]["id"], i)
        if len(selected) == 64:
            break
    for i in sorted(flagged, key=overall):
        selected.setdefault(rows[i]["id"], i)
        if len(selected) == 319:
            break
    return table.take(sorted(selected.values(), key=overall)), len(flagged)


def compare(args, dtype):
    folder = args.output / str(dtype)
    folder.mkdir()
    paths, shards = [], []
    for number, source in enumerate(args.shards):
        table = pq.ParquetFile(source).read()
        schema = pa.schema([field.with_type(compact_type(field.type, field.name, dtype)) for field in table.schema])
        path = folder / f"score-{number:02d}.parquet"
        pq.write_table(table.cast(schema), path, row_group_size=1024)
        paths.append(path)
        shards.append(pq.ParquetFile(path).read())
    manifest = folder / "jobs.json"
    proc, _ = run_cli(args.after, "--shards", *paths, "--write-shard-manifest", manifest)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    table = pa.concat_tables(shards)
    assert len(table) == 35189
    oracle, eligible = reference_queue(table)
    assert len(oracle) == 319

    runs = {}
    for label, tree in (("before", args.before), ("after", args.after)):
        output = folder / (label + ".parquet")
        proc, seconds = run_cli(
            tree,
            "--shard-manifest",
            manifest,
            "--output",
            output,
            "--threshold",
            THRESHOLD,
            "--budget",
            319,
            "--reserve-suite",
            "gsm8k",
            64,
            "--unique-id-key",
            "id",
            "--require-score-provenance",
        )
        runs[label] = {"returncode": proc.returncode, "seconds": seconds}
        if label == "before" and dtype == pa.float16():
            assert proc.returncode == 2 and "has no kernel" in proc.stderr, proc.stderr
            runs[label]["error"] = proc.stderr.splitlines()[-1]
            assert not output.exists()
        else:
            assert proc.returncode == 0, proc.stderr
            output_table = pq.ParquetFile(output).read()
            assert output_table.equals(oracle, check_metadata=True)
            runs[label].update(
                parquet_sha256=checksum(output),
                output_rows=len(output_table),
                ordered_ids_sha256=hashlib.sha256(json.dumps(output_table["id"].to_pylist()).encode()).hexdigest(),
            )
    return {
        "rows": len(table),
        "eligible": eligible,
        "source_sha256": [checksum(p) for p in args.shards],
        "compact_sha256": [checksum(p) for p in paths],
        "threshold": THRESHOLD,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards", type=Path, nargs=4, required=True, help="Four signed score files in original order"
    )
    parser.add_argument("--before", type=Path, required=True, help="Baseline Data-Juicer checkout")
    parser.add_argument("--after", type=Path, required=True, help="Updated Data-Juicer checkout")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    args.shards = [path.resolve() for path in args.shards]
    args.before, args.after, args.output = (p.resolve() for p in (args.before, args.after, args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    results = {"software": {"python": platform.python_version(), "pyarrow": pa.__version__}}
    results["commits"] = {
        label: subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
        for label, tree in (("before", args.before), ("after", args.after))
    }
    for dtype in (pa.float16(), pa.float32()):
        results[str(dtype)] = compare(args, dtype)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
