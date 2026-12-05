"""Compare regex-aware text chunking on a fixed CC-News prefix and long documents."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


REVISION = "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36"
SHARD = f"hf://datasets/vblagoje/cc_news@{REVISION}/plain_text/train-00000-of-00005.parquet"
PATTERN = r"\n\n"
MAX_LEN = 4096
OVERLAP = 64


def prepare(output, prefix):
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
        raise ValueError("Expected 8,192 natural articles")
    natural = output / "natural.parquet"
    pq.write_table(pa.table({"row_id": range(len(texts)), "text": texts}), natural)
    yield "natural", natural, len(texts), sum(map(len, texts))

    repeated = "\n\n".join(texts[:24]) + "\n\n"
    for size_mib in (1, 4, 12):
        size = size_mib << 20
        long_text = (repeated * (size // len(repeated) + 1))[:size]
        inputs = [long_text, *texts[1:24]]
        source = output / f"long-{size_mib}m.parquet"
        pq.write_table(pa.table({"row_id": range(len(inputs)), "text": inputs}), source)
        yield f"long-{size_mib}m", source, len(inputs), sum(map(len, inputs))


def digest(rows):
    result = hashlib.sha256()
    for row in rows:
        result.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        result.update(b"\n")
    return result.hexdigest()


def worker(source):
    from data_juicer.ops.mapper.text_chunk_mapper import TextChunkMapper

    inputs = pq.read_table(source).to_pylist()
    op = TextChunkMapper(max_len=MAX_LEN, overlap_len=OVERLAP, split_pattern=PATTERN)
    start = time.perf_counter()
    chunks = [(row["row_id"], op.get_text_chunks(row["text"])) for row in inputs]
    elapsed = time.perf_counter() - start
    process = psutil.Process()
    metadata = process.memory_info()
    # Windows peak_wset is tracked by the OS, including short-lived allocations.
    peak = getattr(metadata, "peak_wset", None)
    if peak is None:
        import resource

        rss_scale = 1 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
    rows = [{"row_id": row_id, "text": chunk} for row_id, values in chunks for chunk in values]
    print(json.dumps({"seconds": elapsed, "peak_mib": peak / (1 << 20),
                      "rows": len(rows), "ordered_sha256": digest(rows)}))


def timed(command, repo, log):
    paths = [str(repo)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS="1")
    start = time.perf_counter()
    peak = 0
    with log.open("wb") as stream, subprocess.Popen(
        [sys.executable, *map(str, command)], cwd=repo, env=env,
        stdout=stream, stderr=subprocess.STDOUT,
    ) as job:
        process = psutil.Process(job.pid)
        while job.poll() is None:
            try:
                memory = process.memory_info()
                peak = max(peak, getattr(memory, "peak_wset", memory.rss))
            except psutil.NoSuchProcess:
                break
            if time.perf_counter() - start > 240:
                job.kill()
                raise TimeoutError(log)
            time.sleep(0.015)
        if job.wait():
            raise RuntimeError(log)
    return time.perf_counter() - start, peak / (1 << 20)


def cli(source, repo, case):
    recipe = case / "recipe.json"
    output = case / "chunks.parquet"
    config = {"project_name": "regex-aware-chunking", "executor_type": "default",
              "dataset": {"configs": [{"path": source.as_posix(), "type": "local"}]},
              "export_path": output.as_posix(), "export_type": "parquet", "export_shard_size": 0,
              "work_dir": (case / "work").as_posix(), "use_cache": False, "op_fusion": False,
              "np": 1, "process": [{"text_chunk_mapper": {"max_len": MAX_LEN, "num_proc": 1,
              "split_pattern": PATTERN, "overlap_len": OVERLAP}}]}
    recipe.write_text(json.dumps(config), encoding="utf-8")
    elapsed, peak = timed([repo / "tools/process_data.py", "--config", recipe], repo, case / "cli.log")
    rows = pq.read_table(output, columns=["row_id", "text"]).to_pylist()
    return {"seconds": elapsed, "peak_mib": peak, "rows": len(rows), "ordered_sha256": digest(rows)}


def compare(args):
    args.output.mkdir()
    results = {}
    for label, source, rows, chars in prepare(args.output, args.prefix):
        with source.open("rb") as stream:
            source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        record = {"input_rows": rows, "input_chars": chars, "input_sha256": source_digest,
                  "main": [], "candidate": []}
        for index in range(args.repeats):
            repos = [("main", args.main), ("candidate", args.candidate)]
            for label_arm, repo in repos if index % 2 == 0 else reversed(repos):
                case = args.output / f"{label}-{label_arm}-{index}"
                case.mkdir()
                log = case / "kernel.log"
                timed([Path(__file__).resolve(), "--worker", source], repo, log)
                kernel = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                result = {"kernel": kernel, "cli": cli(source, repo, case)}
                record[label_arm].append(result)
                print(label, index, label_arm, result, flush=True)
        outputs = {(run[path]["rows"], run[path]["ordered_sha256"])
                   for arm in ("main", "candidate") for run in record[arm] for path in ("cli", "kernel")}
        if len(outputs) != 1:
            raise ValueError(f"Ordered output mismatch for {label}: {outputs}")
        results[label] = record
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--main", type=lambda path: Path(path).resolve())
    parser.add_argument("--candidate", type=lambda path: Path(path).resolve())
    parser.add_argument("--output", type=lambda path: Path(path).resolve())
    parser.add_argument("--prefix", type=lambda path: Path(path).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    if options.worker:
        worker(options.worker)
    else:
        compare(options)
