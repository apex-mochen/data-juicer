"""Measure the two operators' temporary allocations in fresh processes."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sample(args):
    import psutil
    import pyarrow.parquet as pq

    from data_juicer.ops.filter.flagged_words_filter import FlaggedWordFilter
    from data_juicer.ops.filter.stopwords_filter import StopWordsFilter
    from data_juicer.utils.constant import Fields

    text = pq.ParquetFile(args.input).read_row_group(0, columns=["text"])["text"][0].as_py()
    ops = [StopWordsFilter(stopwords_dir=str(args.assets)), FlaggedWordFilter(flagged_words_dir=str(args.assets))]
    stats = {}
    process = psutil.Process()
    before = process.memory_info()
    start = time.perf_counter()
    ops[0].compute_stats_single({"text": text, Fields.stats: stats})
    ops[1].compute_stats_batched({"text": [text], Fields.stats: [stats]})
    seconds = time.perf_counter() - start
    after = process.memory_info()
    print(json.dumps({"scores": stats, "seconds": seconds, "start_rss_mib": before.rss / (1 << 20),
                      "peak_rss_mib": after.peak_wset / (1 << 20)}))


def compare(args):
    summary = {}
    for path in sorted(args.input.glob("long-*.parquet")):
        runs = {"main": [], "optimized": []}
        for repeat in range(args.repeats):
            arms = (("main", args.main), ("optimized", args.optimized))
            for arm, repo in (arms if repeat % 2 == 0 else reversed(arms)):
                search_path = [str(repo)]
                if os.environ.get("PYTHONPATH"):
                    search_path.append(os.environ["PYTHONPATH"])
                env = dict(os.environ, PYTHONPATH=os.pathsep.join(search_path), PYTHONUTF8="1")
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--input", str(path),
                           "--assets", str(args.assets)]
                output = subprocess.check_output(command, cwd=repo, env=env, text=True, encoding="utf-8")
                row = json.loads(output.splitlines()[-1])
                runs[arm].append(row)
                print(f"{path.stem} {arm} {repeat}: {row}", flush=True)
        assert all(row["scores"] == runs["main"][0]["scores"] for row in runs["main"] + runs["optimized"])
        summary[path.stem] = {"runs": runs, "median": {
            arm: {key: statistics.median(row[key] for row in rows)
                  for key in ("start_rss_mib", "peak_rss_mib", "seconds")}
            for arm, rows in runs.items()
        }}
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    for name in ("input", "assets", "main", "optimized", "output"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    (sample if args.worker else compare)(args)
