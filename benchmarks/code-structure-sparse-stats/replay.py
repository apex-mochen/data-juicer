"""Replay the proposed code structure filter on upstream code with sparse cached stats."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq


def main(repo, output, fixtures):
    output.mkdir()
    rows = []
    sources = sorted((repo / "data_juicer/ops/filter").glob("*.py"))[:64]
    if fixtures is not None:
        rows = [json.loads(line) for line in fixtures.read_text(encoding="utf-8").splitlines()]
    else:
        for source in sources:
            tracked = subprocess.check_output(["git", "show", f"HEAD:{source.relative_to(repo).as_posix()}"],
                                              cwd=repo).decode("utf-8")
            rows.append({"id": source.name, "text": tracked})
        rows.append({"id": "unparseable-control", "text": "def incomplete(:\n    pass\n"})
    paths = [str(repo)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONUTF8="1")
    results = {}
    for label in ("fresh", "partial"):
        case = output / label
        case.mkdir()
        source = case / "input.jsonl"
        prepared = rows if label == "fresh" else [
            dict(row, __dj__stats__={"code_parse_ok": True}) if index == 0 else row
            for index, row in enumerate(rows)
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in prepared), encoding="utf-8")
        result_path = case / "out.parquet"
        recipe = case / "recipe.json"
        recipe.write_text(json.dumps({
            "dataset": {"configs": [{"path": source.as_posix(), "type": "local"}]},
            "export_path": result_path.as_posix(), "export_type": "parquet", "export_shard_size": 0,
            "work_dir": (case / "work").as_posix(), "keep_stats_in_res_ds": True, "np": 1, "use_cache": False,
            "op_fusion": False, "process": [{"code_structure_filter": {"num_proc": 1}}],
        }), encoding="utf-8")
        with (case / "cli.log").open("wb") as log:
            job = subprocess.run([sys.executable, str(repo / "tools/process_data.py"), "--config", str(recipe)],
                                 cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False)
        result = {"exit": job.returncode, "input_rows": len(rows), "has_export": result_path.exists()}
        if result_path.exists():
            table = pq.read_table(result_path)
            exported = table.to_pylist()
            for row in exported:
                stats = row.get("__dj__stats__")
                if isinstance(stats, str):
                    row["__dj__stats__"] = json.loads(stats)
            encoded = json.dumps(exported, sort_keys=True, separators=(",", ":")).encode("utf-8")
            result["output_rows"] = len(exported)
            result["stats_arrow_type"] = str(table.schema.field("__dj__stats__").type)
            result["decoded_ordered_rows_sha256"] = hashlib.sha256(encoded).hexdigest()
            result["ordered_ids_match"] = [row["id"] for row in exported] == [row["id"] for row in rows[:-1]]
        result["observed_stats_errors"] = sorted({
            line for line in (case / "cli.log").read_text(encoding="utf-8").splitlines()
            if line.startswith(("TypeError:", "KeyError:"))
        })
        results[label] = result
        print(label, result)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    main(args.repo.resolve(), args.output.resolve(), args.fixtures)
