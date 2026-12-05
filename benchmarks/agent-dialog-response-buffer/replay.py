import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def prepare(source, work):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    traces = []
    fragments = []
    for trace in rows:
        messages = [{"role": "user", "content": trace["question"]}]
        for step in trace["steps"]:
            messages.append({"role": "assistant", "content": step["raw"]})
            if step.get("observed") is not None:
                observed = step["observed"]
                messages.append({"role": "tool", "content": observed if isinstance(observed, str) else dump(observed).decode()})
        fragments.extend(messages[1:])
        traces.append({"id": trace["id"], "text": trace["question"], "messages": messages})

    expanded = [{**part, "content": "\n".join([part["content"] or ""] * 8)} for part in fragments]
    for name, count in (("natural", 0), ("medium", 1536), ("long", 6144), ("capped", 6144), ("long-payload", 6144)):
        pool = expanded if name == "long-payload" else fragments
        cases = traces if not count else [
            {"id": trace["id"], "text": trace["text"], "messages": [trace["messages"][0], *(
                pool[(i + j) % len(pool)] for j in range(count)
            )]}
            for i, trace in enumerate(traces[:8])
        ]
        path = work / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(cases), path)
        yield name, path, cases, (8192 if name == "capped" else 0)


def run(repo, path, case, cap):
    case.mkdir()
    output = case / "out.parquet"
    recipe = case / "recipe.json"
    recipe.write_bytes(dump({
        "project_name": "normalize-dialogue", "executor_type": "default", "np": 1,
        "dataset": {"configs": [{"type": "local", "path": path.as_posix()}]},
        "export_path": output.as_posix(), "export_type": "parquet", "export_shard_size": 0,
        "work_dir": (case / "run").as_posix(), "use_cache": False, "use_checkpoint": False,
        "op_fusion": False, "keep_stats_in_res_ds": True,
        "process": [{"agent_dialog_normalize_mapper": {
            "num_proc": 1, "batch_size": 1, "history_max_assistant_trace_chars": cap,
        }}],
    }))
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONUTF8="1", HF_HOME=str(case.parent / "hf"),
               TEMP=str(case), TMP=str(case), OMP_NUM_THREADS="1")
    peak = 0
    started = time.perf_counter()
    logfile = case / "cli.log"
    with logfile.open("wb") as log, subprocess.Popen(
        [sys.executable, str(repo / "tools/process_data.py"), "--config", str(recipe)],
        cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as proc:
        pid = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                resident = pid.memory_info().rss
                children = pid.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            for child in children:
                try:
                    resident += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            peak = max(peak, resident)
            if time.perf_counter() - started > 180:
                proc.kill()
                raise TimeoutError(logfile)
            time.sleep(0.025)
        if proc.wait():
            raise RuntimeError(logfile)
    elapsed = time.perf_counter() - started
    rows = pq.read_table(output).to_pylist()
    measurement = {"seconds": elapsed, "rows_per_second": len(rows) / elapsed,
                   "sampled_process_tree_working_set_mib": peak / 2**20, "rows": len(rows),
                   "sha256": hashlib.sha256(dump(rows)).hexdigest()}
    return measurement, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cases", nargs="+", default=["natural", "medium", "long", "capped"])
    args = parser.parse_args()
    args.work.mkdir(parents=True)
    record = {"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "workloads": {}}
    names = {"baseline": args.baseline, "candidate": args.candidate}
    workloads = {name: (path, cases, cap) for name, path, cases, cap in prepare(args.source, args.work)}
    for name in args.cases:
        path, cases, cap = workloads[name]
        measurements = {"messages": sum(len(row["messages"]) for row in cases),
                        "max_messages": max(len(row["messages"]) for row in cases), "assistant_cap": cap,
                        "input_content_chars": sum(len(message["content"] or "") for row in cases
                                                   for message in row["messages"]),
                        "runs": []}
        record["workloads"][name] = measurements
        for i in range(args.repeats):
            pair = {}
            exports = {}
            order = list(names) if i % 2 == 0 else list(reversed(names))
            for variant in order:
                pair[variant], exports[variant] = run(names[variant], path, args.work / f"{name}-{i}-{variant}", cap)
                print(name, i, variant, pair[variant], flush=True)
            if exports["baseline"] != exports["candidate"] or len(exports["baseline"]) != len(cases):
                raise ValueError(f"mismatched rows in {name} pair {i}")
            measurements["runs"].append(pair)
            (args.work / "results.json").write_bytes(dump(record))


if __name__ == "__main__":
    main()
