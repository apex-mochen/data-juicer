"""Compare the pinned CLI replay and check typed partial caches."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def decoded(path):
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if isinstance(row["__dj__stats__"], str):
            row["__dj__stats__"] = json.loads(row["__dj__stats__"])
    return rows


def compare(clean, actual):
    assert [(r["id"], r["text"]) for r in clean] == [(r["id"], r["text"]) for r in actual]
    delta = 0
    for expected, got in zip(clean, actual, strict=True):
        for key, value in expected["__dj__stats__"].items():
            actual_value = got["__dj__stats__"][key]
            if isinstance(value, float):
                delta = max(delta, abs(value - actual_value))
            else:
                assert value == actual_value
    assert delta < 5e-11
    return delta


def run(repo, case, source):
    case.mkdir()
    export = case / "out.parquet"
    recipe = {
        "dataset": {"configs": [{"path": str(source), "type": "local"}]},
        "export_path": str(export), "export_type": "parquet", "export_shard_size": 0,
        "work_dir": str(case / "work"), "keep_stats_in_res_ds": True, "np": 1,
        "use_cache": False, "op_fusion": False,
        "process": [{"code_structure_filter": {"num_proc": 1}}],
    }
    config = case / "recipe.json"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONUTF8="1")
    with (case / "cli.log").open("wb") as log:
        job = subprocess.run(
            [sys.executable, str(repo / "tools/process_data.py"), "--config", str(config)],
            cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False,
        )
    rows = decoded(export) if export.exists() else []
    print(case.name, job.returncode, len(rows), flush=True)
    assert job.returncode == 0
    return rows


def main(repo, proof, case):
    original = decoded(proof / "original/fresh/out.parquet")
    author = decoded(proof / "author/fresh/out.parquet")
    actual = decoded(proof / "author/partial/out.parquet")
    assert original == author
    print("JSONL/OFFLINE FRESH VS PARTIAL:", len(actual), "max difference:", compare(original, actual), flush=True)
    raw = proof / "original/fresh/input.jsonl"
    print("Input SHA-256:", hashlib.sha256(raw.read_bytes()).hexdigest(), flush=True)
    typed = proof / "partial-cache.parquet"
    if not typed.exists():
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        schema = pa.schema([
            ("id", pa.string()),
            ("text", pa.string()),
            ("__dj__stats__", pa.struct([
                ("code_parse_ok", pa.bool_()),
                ("code_comment_ratio", pa.float64()),
                ("code_avg_function_length", pa.float64()),
                ("code_docstring_ratio", pa.float64()),
            ])),
        ])
        for row in rows:
            row["__dj__stats__"] = None
        rows[0]["__dj__stats__"] = original[0]["__dj__stats__"]
        rows[1]["__dj__stats__"] = {"code_parse_ok": True, "code_comment_ratio": 0.0}
        rows[2]["__dj__stats__"] = {"code_parse_ok": None}
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), typed)
    actual = run(repo, proof / case, typed)
    print("Missing valid IDs:", sorted({r["id"] for r in original} - {r["id"] for r in actual}))
    if len(actual) == len(original):
        print("Typed Parquet max difference:", compare(original, actual))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
