"""Benchmark fixed CC-News input through the standalone CLI with and without exact edge checks."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import psutil
import pyarrow.parquet as pq


def timed_run(checkout, source, work, workers, verified):
    work.mkdir()
    outfile = work / "output.parquet"
    options = {
        "num_permutations": 256,
        "num_bands": 32,
        "num_rows_per_band": 8,
        "window_size": 5,
        "representative_score_key": "__dj__stats__.word_rep_ratio",
        "representative_score_order": "min",
    }
    if verified:
        options["verify_jaccard_threshold"] = 0.7
    config = {
        "project_name": "minhash-verified-collisions",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": outfile.as_posix(),
        "export_type": "parquet",
        "keep_stats_in_res_ds": True,
        "np": workers,
        "work_dir": (work / "op").as_posix(),
        "open_tracer": False,
        "use_cache": False,
        "process": [{"document_minhash_deduplicator": options}],
    }
    recipe = work / "recipe.json"
    recipe.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log = work / "driver.log"
    rss_peaks = [0]
    with log.open("wb") as stream:
        start = perf_counter()
        command = [sys.executable, "tools/process_data.py", "--config", str(recipe)]
        with subprocess.Popen(command, cwd=checkout, stdout=stream, stderr=subprocess.STDOUT) as child:
            root = psutil.Process(child.pid)
            stop = Event()

            def measure():
                while not stop.wait(0.05):
                    try:
                        relatives = root.children(recursive=True)
                    except psutil.NoSuchProcess:
                        return
                    total = 0
                    for process in (root, *relatives):
                        try:
                            total += process.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    rss_peaks[0] = max(rss_peaks[0], total)

            sampler = Thread(target=measure)
            sampler.start()
            try:
                status = child.wait()
            finally:
                stop.set()
                sampler.join()
            if status:
                raise subprocess.CalledProcessError(status, command)
        seconds = perf_counter() - start
    ids = pq.read_table(outfile, columns=["row_number"])["row_number"].to_pylist()
    assert ids == sorted(set(ids))
    content = log.read_text(encoding="utf-8", errors="replace")
    verification = re.search(r"exact verification checked (\d+) candidate pairs and merged (\d+)", content)
    stage = re.search(r"OP \[document_minhash_deduplicator\] Done in ([0-9.]+)s", content)
    assert stage and bool(verification) == verified
    with outfile.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return ids, {
        "seconds": seconds,
        "operator_seconds": float(stage.group(1)),
        "sampled_peak_tree_rss_mib": rss_peaks[0] / (1 << 20),
        "sha256": digest,
        "retained": len(ids),
        "verified_pairs": int(verification.group(1)) if verification else None,
        "verified_merges": int(verification.group(2)) if verification else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    input_count = pq.ParquetFile(args.source).metadata.num_rows
    runs = {"unverified": [], "verified": []}
    rows = {}
    for pair in range(1, args.pairs + 1):
        labels = ("unverified", "verified") if pair % 2 else ("verified", "unverified")
        for label in labels:
            ids, trial = timed_run(
                args.checkout.resolve(),
                args.source.resolve(),
                work / f"{pair}-{label}",
                args.workers,
                label == "verified",
            )
            if label in rows:
                assert rows[label] == ids
            rows[label] = ids
            runs[label].append(trial)
            print(pair, label, json.dumps(trial), flush=True)
    for trials in runs.values():
        assert len({trial["sha256"] for trial in trials}) == 1
    result = {
        "input_rows": input_count,
        "workers": args.workers,
        "arms": {
            label: {
                "rows_per_second_median": input_count / median(r["seconds"] for r in trials),
                "operator_seconds_median": median(r["operator_seconds"] for r in trials),
                "peak_tree_rss_mib_median": median(r["sampled_peak_tree_rss_mib"] for r in trials),
                "runs": trials,
            }
            for label, trials in runs.items()
        },
    }
    (work / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
