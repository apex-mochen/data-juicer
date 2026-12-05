"""Compare word-list filters through the standard standalone Data-Juicer pipeline."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def digest(rows):
    result = hashlib.sha256()
    for row in rows:
        result.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode())
        result.update(b"\n")
    return result.hexdigest()


def compare_one(source, case_dir, repo, assets):
    case_dir.mkdir()
    config_path = case_dir / "recipe.json"
    output = case_dir / "scored.parquet"
    config_path.write_text(json.dumps({
        "project_name": "stream-word-ratios", "executor_type": "default",
        "dataset": {"configs": [{"path": source.as_posix(), "type": "local"}]},
        "export_path": output.as_posix(), "export_type": "parquet", "export_shard_size": 0,
        "work_dir": (case_dir / "work").as_posix(), "use_cache": False,
        "keep_stats_in_res_ds": True, "op_fusion": False, "np": 1,
        "process": [
            {"stopwords_filter": {"min_ratio": 0.05, "stopwords_dir": assets.as_posix(), "num_proc": 1}},
            {"flagged_words_filter": {"max_ratio": 0.05, "flagged_words_dir": assets.as_posix(), "num_proc": 1}},
        ],
    }), encoding="utf-8")
    search_path = [str(repo)]
    if os.environ.get("PYTHONPATH"):
        search_path.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(search_path))
    start = time.perf_counter()
    peak = 0
    with (case_dir / "run.log").open("wb") as log:
        with subprocess.Popen(
            [sys.executable, str(repo / "tools/process_data.py"), "--config", str(config_path)],
            cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
        ) as job:
            process = psutil.Process(job.pid)
            while job.poll() is None:
                try:
                    memory = process.memory_info()
                    peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.015)
            if job.wait():
                raise RuntimeError(case_dir / "run.log")
    elapsed = time.perf_counter() - start
    rows = pq.read_table(output).to_pylist()
    return {"seconds": elapsed, "peak_mib": peak / (1 << 20), "retained": len(rows), "rows_sha256": digest(rows)}


def main(args):
    result = {}
    args.output.mkdir()
    if args.source.is_file():
        table = pq.read_table(args.source, columns=["text"]).slice(0, 8192)
        table = table.add_column(0, "row_id", pa.array(range(len(table))))
    else:
        table = pa.concat_tables(
            [pq.read_table(path, columns=["row_id", "text"]) for path in sorted(args.source.glob("*.parquet"))[:4]]
        )
    if len(table) != 8192:
        raise ValueError("Expected 8,192 input rows")
    natural = args.output / "natural.parquet"
    pq.write_table(table, natural)
    samples = table.slice(0, 24).to_pylist()
    source_text = "\n".join(row["text"] for row in samples)
    workloads = [("natural", natural, len(table), sum(map(len, table["text"].to_pylist())))]
    for size_mib in (1, 4, 12):
        size = size_mib << 20
        text = (source_text + "\n") * (size // (len(source_text) + 1) + 1)
        rows = [dict(samples[0], text=text[:size]), *samples[1:]]
        source = args.output / f"long-{size_mib}m.parquet"
        pq.write_table(pa.Table.from_pylist(rows), source)
        workloads.append((f"long-{size_mib}m", source, len(rows), sum(len(row["text"]) for row in rows)))
    for label, source, num_rows, num_chars in workloads:
        runs = {"main": [], "optimized": []}
        for repeat in range(args.repeats):
            ordered = (("main", args.main), ("optimized", args.optimized))
            for arm, repo in (ordered if repeat % 2 == 0 else reversed(ordered)):
                path = args.output / f"{label}-{arm}-{repeat}"
                row = compare_one(source, path, repo, args.assets)
                runs[arm].append(row)
                print(f"{label} {arm} {repeat}: {row}", flush=True)
        all_runs = runs["main"] + runs["optimized"]
        assert len({row["rows_sha256"] for row in all_runs}) == 1
        assert all_runs[0]["retained"] > 0
        summary = {}
        for arm, values in runs.items():
            secs = statistics.median(row["seconds"] for row in values)
            summary[arm] = {"seconds": secs, "chars_per_second": num_chars / secs, "rows_per_second": num_rows / secs,
                            "peak_mib": statistics.median(row["peak_mib"] for row in values)}
        result[label] = {"rows": num_rows, "chars": num_chars, "runs": runs, "median": summary}
        (args.output / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "optimized", "source", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    main(parser.parse_args())
