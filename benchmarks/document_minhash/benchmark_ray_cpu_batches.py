"""Time real Ray CPU calc_minhash batches with and without competing workers."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pyarrow.parquet as pq


def worker(args):
    from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as mod

    messages = []

    def actor(destination):
        def receive(pairs):
            messages.extend((destination, key.hex(), uid) for key, uid in pairs)

        return SimpleNamespace(add_key_value_pairs=SimpleNamespace(remote=receive))

    op = mod.RayBTSMinhashDeduplicator(
        tokenization="character", window_size=10, num_permutations=128, jaccard_threshold=0.7
    )
    op.union_find_parallel_num = 2
    op.union_find_list = [actor(destination) for destination in range(op.union_find_parallel_num)]
    mod.ray = SimpleNamespace(get=lambda refs: refs)
    rows = pq.read_table(args.input, columns=["text"])["text"].slice(args.start, args.count).combine_chunks()
    started = perf_counter()
    for offset in range(0, len(rows), 256):
        batch = rows.slice(offset, 256)
        first_uid = args.start + offset
        op.calc_minhash(batch, range(first_uid, first_uid + len(batch)))
    finished = perf_counter()
    messages.sort(key=lambda entry: (entry[2], entry[0], entry[1]))
    print(
        json.dumps(
            {
                "rows": len(rows),
                "started": started,
                "finished": finished,
                "seconds": finished - started,
                "band_sha256": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
            }
        ),
        flush=True,
    )


def replay(args, checkout, worker_count, row_count, folder):
    folder.mkdir()
    env = os.environ | {"PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath])}
    bounds = [i * row_count // worker_count for i in range(worker_count + 1)]

    def run_partition(index):
        command = [
            sys.executable,
            __file__,
            "--worker",
            "--input",
            str(args.input),
            "--start",
            str(bounds[index]),
            "--count",
            str(bounds[index + 1] - bounds[index]),
        ]
        log = folder / f"worker-{index}.log"
        with log.open("wb") as output:
            subprocess.run(
                command, env=env, cwd=checkout, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=120
            )
        return json.loads(log.read_text(encoding="utf-8").splitlines()[-1])

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        workers = list(pool.map(run_partition, range(worker_count)))
    return {
        "wall_span_s": max(row["finished"] for row in workers) - min(row["started"] for row in workers),
        "total_worker_s": sum(row["seconds"] for row in workers),
        "workers": workers,
    }


def main(args):
    args.output.mkdir(parents=True)
    row_count = pq.ParquetFile(args.input).metadata.num_rows
    arms = {"before": args.before, "after": args.after}
    report = {
        "python": sys.version.split()[0],
        "numpy": importlib.metadata.version("numpy"),
        "input_rows": row_count,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=checkout).strip()
            for arm, checkout in arms.items()
        },
        "profiles": {},
    }
    for worker_count in args.workers:
        runs = {arm: [] for arm in arms}
        expected = None
        for trial in range(args.pairs):
            for arm in arms if trial % 2 == 0 else reversed(arms):
                row = replay(args, arms[arm], worker_count, row_count, args.output / f"w{worker_count}-{trial}-{arm}")
                assert sum(worker["rows"] for worker in row["workers"]) == row_count
                identity = [(worker["rows"], worker["band_sha256"]) for worker in row["workers"]]
                expected = identity if expected is None else expected
                assert identity == expected, (worker_count, trial, arm)
                runs[arm].append(row)
                print(worker_count, trial, arm, row["wall_span_s"], row["total_worker_s"], flush=True)
        report["profiles"][worker_count] = {
            "runs": runs,
            "medians": {
                arm: {key: median(row[key] for row in rows) for key in ("wall_span_s", "total_worker_s")}
                for arm, rows in runs.items()
            },
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--extra-pythonpath", action="append", type=Path, default=[])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    required = ("input", "start", "count") if args.worker else ("input", "before", "after", "output")
    if any(getattr(args, name) is None for name in required):
        parser.error("provide " + ", ".join(f"--{name}" for name in required))
    if args.pairs < 1 or min(args.workers) < 1 or len(set(args.workers)) != len(args.workers):
        parser.error("use positive pairs and distinct positive worker counts")
    worker(args) if args.worker else main(args)
