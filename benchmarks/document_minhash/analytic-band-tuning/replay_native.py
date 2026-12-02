"""Check distributed native MinHash at a real automatic-layout crossover."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

BASE = "3ce7b1272c3d4434daeaece47e0f6f7e3bc271d4"
CANDIDATE = "156076efe0a6ab07817d98310e9585db57ef309c"
RAY = "2.51.0"
OPERATOR = "ray_bts_minhash_cpp_deduplicator"
THRESHOLDS = {
    "below": (0.7007041262203297, (25, 10)),
    "above": (0.7007041282203297, (23, 11)),
}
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

    def observe(*args, **kwargs):
        layout = original_optimal_param(*args, **kwargs)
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
                    "num_permutations": 256,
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
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--child", choices=tuple(THRESHOLDS))
    a = p.parse_args()
    if a.child:
        child(a.input, a.output, *THRESHOLDS[a.child])
        return

    assert sha(a.input) == INPUT_SHA
    candidate_code = subprocess.check_output(
        [
            "git",
            "show",
            f"{CANDIDATE}:data_juicer/ops/deduplicator/document_minhash_deduplicator.py",
        ],
        cwd=a.candidate,
    )
    local_code = (
        a.candidate / "data_juicer/ops/deduplicator/document_minhash_deduplicator.py"
    ).read_bytes()
    assert candidate_code.replace(b"\r\n", b"\n") == local_code.replace(b"\r\n", b"\n")
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=a.base, text=True
        ).strip()
        == BASE
    )
    assert sha(a.base / "data_juicer/ops/deduplicator/minhash.pyd") == sha(
        a.candidate / "data_juicer/ops/deduplicator/minhash.pyd"
    )
    a.output.mkdir()
    summary = {
        "input_sha256": INPUT_SHA,
        "input_rows": 544,
        "permutations": 256,
        "arms": {},
    }
    for side in THRESHOLDS:
        reports = {}
        for arm in ("base", "candidate") if side == "below" else ("candidate", "base"):
            work = a.output / f"{side}-{arm}"
            work.mkdir()
            root = getattr(a, arm)
            env = os.environ | {
                "PYTHONPATH": str(root) + os.pathsep + os.environ["PYTHONPATH"]
            }
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(a.base),
                str(a.candidate),
                str(a.input),
                str(work),
                "--child",
                side,
            ]
            with (work / "run.log").open("wb") as logs:
                subprocess.run(
                    cmd,
                    cwd=root,
                    env=env,
                    stdout=logs,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            reports[arm] = json.loads((work / "report.json").read_text(encoding="utf8"))
            print(side, arm, reports[arm], flush=True)
        for key in (
            "layout",
            "retained_rows",
            "ordered_ids_sha256",
            "records_by_id_sha256",
            "records_in_order_sha256",
        ):
            assert reports["base"][key] == reports["candidate"][key], (
                side,
                key,
                reports,
            )
        summary["arms"][side] = reports
        (a.output / "results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
