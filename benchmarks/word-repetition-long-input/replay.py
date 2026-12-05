"""Compare repetition scoring and complete Data-Juicer export on Windows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


MAX_RATIO = 0.08
SHARD = (
    "hf://datasets/vblagoje/cc_news@81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/"
    "plain_text/train-00000-of-00005.parquet"
)


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode()


def result(rows, elapsed, peak):
    return {"seconds": elapsed, "peak_mib": peak / 2**20, "rows": len(rows),
            "sha256": hashlib.sha256(dump(rows)).hexdigest()}


def worker(source, kind):
    from data_juicer.ops import OPERATORS
    from data_juicer.utils.constant import Fields

    inputs = pq.read_table(source).to_pydict()
    inputs[Fields.stats] = [{} for _ in inputs["row_id"]]
    operator = OPERATORS.modules[f"{kind}_repetition_filter"](max_ratio=MAX_RATIO)
    score_key = f"{kind}_rep_ratio"
    start = time.perf_counter()
    operator.compute_stats_batched(inputs)
    keep = list(operator.process_batched(inputs))
    elapsed = time.perf_counter() - start
    process = psutil.Process().memory_info()
    rows = [(key, stats[score_key]) for key, stats, flag in zip(
        inputs["row_id"], inputs[Fields.stats], keep, strict=True) if flag]
    proof = result(rows, elapsed, process.peak_wset)
    all_scores = [stats[score_key] for stats in inputs[Fields.stats]]
    proof["all_scores_sha256"] = hashlib.sha256(dump(all_scores)).hexdigest()
    print(json.dumps(proof))


def child(repo, args, log):
    original_path = os.environ.get("PYTHONPATH", "")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(repo), original_path]), PYTHONUTF8="1",
               OMP_NUM_THREADS="1")
    start = time.perf_counter()
    peak = 0
    tree_peak = 0
    with log.open("wb") as stream, subprocess.Popen(
        [sys.executable, *map(str, args)], cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT,
    ) as job:
        proc = psutil.Process(job.pid)
        while job.poll() is None:
            try:
                memory = proc.memory_info()
                peak = max(peak, memory.peak_wset)
                resident = memory.rss
                for worker_process in proc.children(recursive=True):
                    try:
                        resident += worker_process.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                tree_peak = max(tree_peak, resident)
            except psutil.NoSuchProcess:
                break
            if time.perf_counter() - start > 240:
                job.kill()
                raise TimeoutError(log)
            time.sleep(0.05)
        if job.wait():
            raise RuntimeError(log)
    return time.perf_counter() - start, peak, tree_peak


def pipeline(repo, case, source, kind):
    output = case / "out.parquet"
    recipe = case / "recipe.json"
    recipe.write_bytes(dump({
        "project_name": "repetition-replay", "executor_type": "default", "np": 1,
        "dataset": {"configs": [{"path": source.as_posix(), "type": "local"}]},
        "export_path": output.as_posix(), "export_type": "parquet", "export_shard_size": 0,
        "work_dir": (case / "work").as_posix(), "keep_stats_in_res_ds": True,
        "use_cache": False, "use_checkpoint": False, "op_fusion": False,
        "process": [{f"{kind}_repetition_filter": {"max_ratio": MAX_RATIO, "num_proc": 1}}],
    }))
    elapsed, peak, tree_peak = child(
        repo, [repo / "tools" / "process_data.py", "--config", recipe], case / "cli.log"
    )
    rows = [(row["row_id"], row["__dj__stats__"][f"{kind}_rep_ratio"]) for row in pq.read_table(output).to_pylist()]
    return {**result(rows, elapsed, peak), "tree_peak_mib": tree_peak / 2**20}


def prepare(prefix, output):
    if prefix is None:
        from huggingface_hub import HfFileSystem

        texts = []
        with HfFileSystem(token=False).open(SHARD, "rb", block_size=4 << 20) as source:
            for batch in pq.ParquetFile(source).iter_batches(batch_size=4096, columns=["text"]):
                texts.extend(text for text in batch.column(0).to_pylist()
                             if len(re.findall(r"[^\W_]+", text.casefold())) >= 64)
                if len(texts) >= 8192:
                    break
        texts = texts[:8192]
    else:
        texts = pq.read_table(prefix, columns=["text"])["text"].to_pylist()
    if len(texts) != 8192:
        raise ValueError("expected 8,192 input articles")
    natural = output / "natural.parquet"
    pq.write_table(pa.table({"row_id": range(len(texts)), "text": texts}), natural)
    yield "natural", natural, texts
    joined = "\n\n".join(text * (index % 4 + 1) for index, text in enumerate(texts))
    for mib in (0.5, 2, 6, 12):
        case = f"mixed-{mib:g}m"
        rows = [joined[:int(mib * 2**20)], *texts[:32], "a" * 4096]
        source = output / f"{case}.parquet"
        pq.write_table(pa.table({"row_id": range(len(rows)), "text": rows}), source)
        yield case, source, rows


def compare(args):
    args.output.mkdir()
    proof = {}
    for label, source, rows in prepare(args.prefix, args.output):
        if args.workload is not None and label != args.workload:
            continue
        record = {"input_rows": len(rows), "input_chars": sum(map(len, rows)),
                  "input_sha256": hashlib.sha256(dump(rows)).hexdigest(), "main": [], "candidate": []}
        for index in range(args.repeats):
            arms = [("main", args.main), ("candidate", args.candidate)]
            for name, repo in arms if index % 2 == 0 else reversed(arms):
                case = args.output / f"{label}-{name}-{index}"
                case.mkdir()
                log = case / "kernel.log"
                child(repo, [Path(__file__).resolve(), "--worker", source, "--operator", args.operator], log)
                kernel = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                trial = {"kernel": kernel, "cli": pipeline(repo, case, source, args.operator)}
                record[name].append(trial)
                print(label, name, index, trial, flush=True)
        runs = record["main"] + record["candidate"]
        if len({run[stage]["sha256"] for run in runs for stage in ("kernel", "cli")}) != 1:
            raise ValueError(f"{label} produced different retained rows, order or stats")
        if len({run["kernel"]["all_scores_sha256"] for run in runs}) != 1:
            raise ValueError(f"{label} produced different scores")
        proof[label] = record
        (args.output / "results.json").write_bytes(dump(proof) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("worker", "main", "candidate", "prefix", "output"):
        parser.add_argument(f"--{field}", type=lambda path: Path(path).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--operator", choices=("char", "word"), required=True)
    parser.add_argument("--workload", choices=("natural", "mixed-0.5m", "mixed-2m", "mixed-6m", "mixed-12m"))
    options = parser.parse_args()
    if options.worker:
        worker(options.worker, options.operator)
    else:
        compare(options)
