"""Compare nested MinHash score reads on the same scored CC-News input."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OP = "document_minhash_deduplicator"
STATS = "__dj__stats__"
SCORE = "word_rep_ratio"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wide_input(source, target):
    """Add a 64-value sibling array without changing the score or text."""
    table = pq.read_table(source)
    stats = table[STATS].combine_chunks()
    score = pc.struct_field(stats, SCORE)
    values = np.repeat(score.to_numpy(), 64)
    features = pa.FixedSizeListArray.from_arrays(pa.array(values), 64)
    wide = pa.StructArray.from_arrays(
        [*stats.flatten(), features],
        names=[*(field.name for field in stats.type), "other_model_scores"],
        mask=pc.is_null(stats),
    )
    index = table.schema.get_field_index(STATS)
    pq.write_table(table.set_column(index, STATS, wide), target)


def timed_run(root, source, work, workers, paths):
    work.mkdir()
    out_file = work / "output.parquet"
    op_dir = work / "op"
    recipe = {
        "project_name": "nested-minhash-score-projection",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": out_file.as_posix(),
        "export_type": "parquet",
        "keep_stats_in_res_ds": True,
        "np": workers,
        "work_dir": op_dir.as_posix(),
        "open_tracer": True,
        "trace_num": 256,
        "trace_keys": ["row_number"],
        "use_cache": False,
        "process": [
            {
                OP: {
                    "num_permutations": 256,
                    "num_bands": 32,
                    "num_rows_per_band": 8,
                    "window_size": 5,
                    "representative_score_key": f"{STATS}.{SCORE}",
                    "representative_score_order": "min",
                }
            }
        ],
    }
    config = work / "recipe.json"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), *paths]))
    log = work / "driver.log"
    with log.open("wb") as stream:
        start = perf_counter()
        command = [sys.executable, "tools/process_data.py", "--config", str(config)]
        with subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT) as child:
            root_process = psutil.Process(child.pid)
            stop = Event()
            peak = [0]

            def sample_rss():
                while not stop.wait(0.05):
                    try:
                        processes = [root_process, *root_process.children(recursive=True)]
                    except psutil.NoSuchProcess:
                        return
                    total = 0
                    for process in processes:
                        try:
                            total += process.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    peak[0] = max(peak[0], total)

            sampler = Thread(target=sample_rss)
            sampler.start()
            try:
                status = child.wait()
            finally:
                stop.set()
                sampler.join()
            if status:
                raise subprocess.CalledProcessError(status, command)
        seconds = perf_counter() - start
    ids = pq.read_table(out_file, columns=["row_number"])["row_number"].to_pylist()
    assert ids == sorted(set(ids))
    [trace] = list(op_dir.rglob(f"duplicate-{OP}.jsonl"))
    with trace.open(encoding="utf-8") as stream:
        trace_rows = sum(1 for line in stream if line.strip())
    assert trace_rows > 0
    match = re.search(rf"OP \[{OP}\] Done in ([\d.]+)s", log.read_text(encoding="utf-8", errors="replace"))
    return {
        "seconds": seconds,
        "operator_seconds": float(match.group(1)),
        "peak_process_tree_rss_mib": peak[0] / (1 << 20),
        "retained": len(ids),
        "selected_id_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "output_sha256": sha256(out_file),
        "trace_sha256": sha256(trace),
        "trace_rows": trace_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    roots = {"baseline": args.baseline.resolve(), "optimized": args.optimized.resolve()}
    paths = [
        path
        for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if path and Path(path).resolve() not in roots.values()
    ]
    work = args.work.resolve()
    work.mkdir()
    wide = work / "wide.parquet"
    wide_input(args.source, wide)
    workloads = {"ordinary": args.source.resolve(), "wide_stats": wide}
    receipt = {"workers": args.workers, "workloads": {}}
    for name, source in workloads.items():
        trials = {label: [] for label in roots}
        count = pq.ParquetFile(source).metadata.num_rows
        for pair in range(1, args.pairs + 1):
            order = list(roots) if pair % 2 else list(reversed(roots))
            for label in order:
                trial = timed_run(roots[label], source, work / f"{name}-{pair}-{label}", args.workers, paths)
                trials[label].append(trial)
                print(name, pair, label, json.dumps(trial), flush=True)
        for field in ("output_sha256", "trace_sha256", "selected_id_sha256", "trace_rows"):
            assert len({trial[field] for runs in trials.values() for trial in runs}) == 1
        receipt["workloads"][name] = {
            "input_rows": count,
            "input_sha256": sha256(source),
            "runs": trials,
            "medians": {
                label: {
                    "rows_per_second": count / median(run["seconds"] for run in runs),
                    **{
                        field: median(run[field] for run in runs)
                        for field in ("seconds", "operator_seconds", "peak_process_tree_rss_mib")
                    },
                }
                for label, runs in trials.items()
            },
        }
        (work / "results.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    ids = {runs["runs"]["optimized"][0]["selected_id_sha256"] for runs in receipt["workloads"].values()}
    assert len(ids) == 1


if __name__ == "__main__":
    main()
