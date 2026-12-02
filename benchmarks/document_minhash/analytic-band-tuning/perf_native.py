"""Measure cold-start layout selection in the complete native Ray MinHash recipe."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

BASE = "3ce7b1272c3d4434daeaece47e0f6f7e3bc271d4"
CANDIDATE = "156076efe0a6ab07817d98310e9585db57ef309c"
RAY = "2.51.0"
OPERATOR = "ray_bts_minhash_cpp_deduplicator"
PERMUTATIONS = 4096
THRESHOLD = 0.7
EXPECTED_LAYOUT = (240, 17)
INPUT_SHA = "d9ec436e5220de356bd2d800d972c36021ce3436450861ff37bfa99d13a71ec2"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(rows):
    return hashlib.sha256(
        json.dumps(
            rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def child(source, work, threshold, expected_layout):
    import ray
    import scipy
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    assert ray.__version__ == RAY
    original_optimal_param = native.optimal_param
    layout_calls = []
    layout_seconds = []

    def observe(*args, **kwargs):
        start = perf_counter()
        layout = original_optimal_param(*args, **kwargs)
        layout_seconds.append(perf_counter() - start)
        layout_calls.append(layout)
        return layout

    native.optimal_param = observe
    config = {
        "project_name": "native-minhash-layout-crossover",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": (work / "output.parquet").as_posix(),
        "export_type": "parquet",
        "keep_stats_in_res_ds": True,
        "executor_type": "ray",
        "ray_address": "auto",
        "work_dir": (work / "op").as_posix(),
        "job_id": work.name,
        "override_num_blocks": 8,
        "open_tracer": False,
        "auto_op_parallelism": False,
        "process": [
            {
                OPERATOR: {
                    "tokenization": "space",
                    "lowercase": True,
                    "window_size": 5,
                    "num_permutations": PERMUTATIONS,
                    "jaccard_threshold": threshold,
                    "union_find_parallel_num": 2,
                }
            }
        ],
    }
    recipe = work / "recipe.json"
    recipe.write_text(json.dumps(config, indent=2), encoding="utf-8")
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=192 << 20,
        include_dashboard=False,
        _temp_dir=str(work / "ray"),
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        sys.argv = ["tools/process_data.py", "--config", str(recipe)]
        started = perf_counter()
        runpy.run_path(sys.argv[0], run_name="__main__")
        elapsed = perf_counter() - started
        assert layout_calls and all(x == expected_layout for x in layout_calls), (
            layout_calls
        )
        result = work / "output.parquet"
        files = [result] if result.is_file() else sorted(result.rglob("*.parquet"))
        rows = [row for file in files for row in pq.read_table(file).to_pylist()]
        ids = [rec["row_number"] for rec in rows]
        assert len(ids) == len(set(ids)) and len(rows) < 544
        original = {r["row_number"]: r for r in pq.read_table(source).to_pylist()}
        assert all(
            all(row[k] == v for k, v in original[row["row_number"]].items())
            for row in rows
        )
        report = dict(
            layout=expected_layout,
            observed_layout_calls=layout_calls,
            layout_seconds=layout_seconds,
            retained_rows=len(ids),
            ordered_ids_sha256=digest(ids),
            records_by_id_sha256=digest(sorted(rows, key=lambda x: x["row_number"])),
            records_in_order_sha256=digest(rows),
            elapsed_excluding_cluster_start_s=elapsed,
            ray=ray.__version__,
            scipy=scipy.__version__,
            pyarrow=pa.__version__,
        )
        (work / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child(args.input, args.output, THRESHOLD, EXPECTED_LAYOUT)
        return
    if args.pairs < 1:
        parser.error("Expected a positive number of pairs")
    assert sha(args.input) == INPUT_SHA
    path = "data_juicer/ops/deduplicator/document_minhash_deduplicator.py"
    for tree, commit in ((args.base, BASE), (args.candidate, CANDIDATE)):
        code = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=tree)
        assert code.replace(b"\r\n", b"\n") == (tree / path).read_bytes().replace(
            b"\r\n", b"\n"
        )
    for binary in ("minhash.pyd", "tokenize.pyd"):
        path = Path("data_juicer/ops/deduplicator") / binary
        assert sha(args.base / path) == sha(args.candidate / path)
    args.output.mkdir()
    rows = []
    summary = {
        "base": BASE,
        "candidate": CANDIDATE,
        "input_sha256": INPUT_SHA,
        "input_rows": 544,
        "permutations": PERMUTATIONS,
        "threshold": THRESHOLD,
        "runs": rows,
    }
    for pair in range(1, args.pairs + 1):
        order = ("base", "candidate") if pair % 2 == 1 else ("candidate", "base")
        for arm in order:
            work = args.output / f"{pair}-{arm}"
            work.mkdir()
            tree = getattr(args, arm)
            env = os.environ | {
                "PYTHONPATH": str(tree) + os.pathsep + os.environ.get("PYTHONPATH", "")
            }
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(args.base),
                str(args.candidate),
                str(args.input),
                str(work),
                "--child",
            ]
            with (work / "run.log").open("wb") as log:
                start = perf_counter()
                subprocess.run(
                    cmd,
                    cwd=tree,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
                full = perf_counter() - start
            row = json.loads((work / "report.json").read_text(encoding="utf8"))
            assert len(row["layout_seconds"]) == 1
            row.update(
                pair=pair,
                arm=arm,
                full_seconds=full,
                layout_seconds=row["layout_seconds"][0],
            )
            if rows:
                for key in (
                    "layout",
                    "retained_rows",
                    "ordered_ids_sha256",
                    "records_in_order_sha256",
                ):
                    assert row[key] == rows[0][key], (key, row)
            rows.append(row)
            print(json.dumps(row), flush=True)
        fields = ("full_seconds", "layout_seconds", "elapsed_excluding_cluster_start_s")
        summary["median"] = {
            arm: {
                key: median(r[key] for r in rows if r["arm"] == arm) for key in fields
            }
            for arm in order
        }
        (args.output / "results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
