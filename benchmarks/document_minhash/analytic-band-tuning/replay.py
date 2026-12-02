"""Compare cold-start MinHash CLI recipes that choose their LSH layout."""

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

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

OP = "document_minhash_deduplicator"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_input(source, target, rows=512, duplicates=32):
    batch = next(pq.ParquetFile(source).iter_batches(batch_size=rows))
    table = pa.Table.from_batches([batch])
    assert len(table) == rows
    column = table.schema.get_field_index("row_number")
    assert table["row_number"].to_pylist() == list(range(rows))
    copied = table.slice(0, duplicates).set_column(
        column,
        table.schema.field(column),
        pa.array(range(rows, rows + duplicates), type=table.schema.field(column).type),
    )
    pq.write_table(pa.concat_tables([table, copied]), target)
    return rows + duplicates


def timed_run(root, source, work, permutations, workers, search_paths, *, threshold=0.7):
    work.mkdir()
    out = work / "output.parquet"
    op_dir = work / "op"
    cfg = work / "recipe.json"
    config = {
        "project_name": "minhash-automatic-layout",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": out.as_posix(),
        "export_type": "parquet",
        "keep_stats_in_res_ds": True,
        "np": workers,
        "work_dir": op_dir.as_posix(),
        "open_tracer": True,
        "trace_num": 64,
        "trace_keys": ["row_number"],
        "use_cache": False,
        "process": [
            {
                OP: {
                    "num_permutations": permutations,
                    "jaccard_threshold": threshold,
                    "window_size": 5,
                }
            }
        ],
    }
    cfg.write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), *search_paths]))
    command = [sys.executable, "tools/process_data.py", "--config", str(cfg)]
    log = work / "driver.log"
    with log.open("wb") as stream:
        start = perf_counter()
        with subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT) as child:
            process = psutil.Process(child.pid)
            stop = Event()
            peak = [0]

            def sample_memory():
                while not stop.wait(0.05):
                    try:
                        processes = [process, *process.children(recursive=True)]
                    except psutil.NoSuchProcess:
                        return
                    total = 0
                    for item in processes:
                        try:
                            total += item.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    peak[0] = max(peak[0], total)

            thread = Thread(target=sample_memory)
            thread.start()
            try:
                status = child.wait()
            finally:
                stop.set()
                thread.join()
            if status:
                raise subprocess.CalledProcessError(status, command)
        elapsed = perf_counter() - start
    [trace] = list(op_dir.rglob(f"duplicate-{OP}.jsonl"))
    output_ids = pq.read_table(out, columns=["row_number"])["row_number"].to_pylist()
    assert output_ids == sorted(set(output_ids))
    op_match = re.search(rf"OP \[{OP}\] Done in ([\d.]+)s", log.read_text(encoding="utf8", errors="replace"))
    assert op_match
    return {
        "elapsed_seconds": elapsed,
        "operator_seconds": float(op_match.group(1)),
        "peak_tree_rss_mib": peak[0] / (1 << 20),
        "retained_rows": len(output_ids),
        "output_sha256": checksum(out),
        "trace_sha256": checksum(trace),
        "trace_rows": len(trace.read_text(encoding="utf8").splitlines()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--permutations", type=int, nargs="+", default=[128, 1024, 4096])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    source = work / "prepared.parquet"
    rows = make_input(args.source.resolve(), source)
    roots = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    paths = [
        path
        for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if path and Path(path).resolve() not in roots.values()
    ]
    receipt = {"input_rows": rows, "input_sha256": checksum(source), "workers": args.workers, "arms": {}}
    for n in args.permutations:
        runs = {arm: [] for arm in roots}
        for pair in range(1, args.pairs + 1):
            for arm in roots if pair % 2 else reversed(roots):
                run = timed_run(roots[arm], source, work / f"{n}-{pair}-{arm}", n, args.workers, paths)
                runs[arm].append(run)
                print(n, pair, arm, json.dumps(run), flush=True)
        for field in ("output_sha256", "trace_sha256", "retained_rows", "trace_rows"):
            assert len({trial[field] for trials in runs.values() for trial in trials}) == 1
        receipt["arms"][n] = {
            "runs": runs,
            "medians": {
                arm: {
                    "rows_per_second": rows / median(run["elapsed_seconds"] for run in runs[arm]),
                    **{
                        field: median(run[field] for run in runs[arm])
                        for field in ("elapsed_seconds", "operator_seconds", "peak_tree_rss_mib")
                    },
                }
                for arm in roots
            },
        }
        (work / "results.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
