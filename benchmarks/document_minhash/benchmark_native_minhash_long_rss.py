"""Sample the Windows native MinHash calculator process during batch hashing."""

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from unittest.mock import Mock, patch

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def fixture(source, work):
    texts = pq.read_table(source, columns=["text"])["text"].to_pylist()
    longest = sorted(texts, key=len, reverse=True)[:640]
    long = [(text + "\n") * max(1, 65536 // len(text)) for text in longest]
    for label, rows in (("long-unique", long), ("long-adjacent", [text for text in long[:160] for _ in range(4)])):
        pq.write_table(pa.table({"text": rows}), work / f"{label}.parquet")


def worker(input_path):
    sys.path.insert(0, str(Path.cwd()))
    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    texts = pq.read_table(input_path, columns=["text"])["text"]
    actor = Mock()
    runtime = Mock()
    runtime.get_runtime_context.return_value.get_node_id.return_value = "benchmark"
    runtime.get_actor.return_value = actor
    with patch.object(native, "ray", runtime):
        calculator = native.MinhashCalculator(1, 32, 8, 4, 2, "text", "space", 5)
        print(f"ready {os.getpid()}", flush=True)
        assert sys.stdin.readline() == "go\n"
        start = perf_counter()
        calculator.calc_minhash(texts, uid_begin=4096)
        elapsed = perf_counter() - start
        print(json.dumps({"seconds": elapsed}), flush=True)
        assert sys.stdin.readline() == "results\n"

    submission = actor.set_hash_pairs.remote.call_args.args
    bands, links = submission if len(submission) == 2 else (*submission, [])
    first_index = {}
    expected_links = []
    for uid, scalar in enumerate(texts, 4096):
        anchor = first_index.setdefault(scalar.as_py(), uid)
        if uid != anchor:
            expected_links.append((uid, anchor))
    if len(submission) == 2 and links != expected_links:
        raise AssertionError("mismatched UID links")
    anchors = set(first_index.values())
    projected = sorted((partition, value.hex(), uid) for partition, value, uid in bands if uid in anchors)
    print(
        json.dumps(
            {
                "rows": len(texts),
                "distinct": len(anchors),
                "band_pairs": len(bands),
                "links": len(links),
                "anchor_bands_sha256": hashlib.sha256(json.dumps(projected).encode()).hexdigest(),
            }
        ),
        flush=True,
    )


def run(cwd, input_path, log_path, dep_path):
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(cwd), str(dep_path)]), "PYTHONUTF8": "1"}
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            [sys.executable, __file__, "--worker", str(input_path)],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf-8",
        ) as child,
    ):
        signal = child.stdout.readline().strip()
        if not signal.startswith("ready "):
            raise RuntimeError(f"Unexpected probe startup {signal!r}, see {log_path}")
        process = psutil.Process(int(signal.split()[1]))
        initial = process.memory_info()
        peak = initial.rss
        private_peak = initial.private
        child.stdin.write("go\n")
        child.stdin.flush()
        # The worker pauses after timing until the parent has sampled its final RSS.
        output = queue.Queue()
        thread = threading.Thread(target=lambda: output.put(child.stdout.readline()), daemon=True)
        thread.start()
        deadline = perf_counter() + 180
        while output.empty():
            sample = process.memory_info()
            peak = max(peak, sample.rss)
            private_peak = max(private_peak, sample.private)
            if perf_counter() > deadline:
                child.kill()
                raise TimeoutError(log_path)
            sleep(0.002)
        try:
            sample = process.memory_info()
            peak = max(peak, sample.rss)
            private_peak = max(private_peak, sample.private)
            result = json.loads(output.get_nowait())
        except (psutil.Error, ValueError) as error:
            raise RuntimeError(f"Probe exited, see {log_path}") from error
        child.stdin.write("results\n")
        child.stdin.flush()
        result.update(json.loads(child.stdout.readline()))
        assert child.wait(timeout=20) == 0
    return result | {
        "peak_rss_delta_mib": (peak - initial.rss) / 2**20,
        "initial_rss_mib": initial.rss / 2**20,
        "peak_private_delta_mib": (private_peak - initial.private) / 2**20,
        "initial_private_mib": initial.private / 2**20,
    }


def main(args):
    args.output.mkdir()
    fixture(args.input, args.output)
    arms = {"upstream": args.upstream, "current": args.current, "candidate": args.candidate}
    report = {}
    for layout in ("long-unique", "long-adjacent"):
        input_path = args.output / f"{layout}.parquet"
        group = {arm: [] for arm in arms}
        for pair in range(args.pairs):
            for arm in arms if pair % 2 == 0 else reversed(arms):
                data = run(arms[arm], input_path, args.output / f"{layout}-{pair}-{arm}.log", args.deps)
                group[arm].append(data)
                print(layout, pair, arm, json.dumps(data), flush=True)
        assert len({data["anchor_bands_sha256"] for runs in group.values() for data in runs}) == 1
        report[layout] = {
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "runs": group,
            "medians": {
                arm: {
                    key: median(run[key] for run in runs)
                    for key in ("seconds", "peak_rss_delta_mib", "peak_private_delta_mib", "band_pairs", "links")
                }
                for arm, runs in group.items()
            },
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(layout, report[layout]["medians"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "input", "output", "upstream", "current", "candidate", "deps"):
        parser.add_argument(f"--{name}", type=lambda p: Path(p).resolve())
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This probe reports Windows process working set and private bytes")
    if args.worker:
        worker(args.worker)
    elif all((args.input, args.output, args.upstream, args.current, args.candidate, args.deps)) and args.pairs > 0:
        main(args)
    else:
        parser.error("Provide --input, --output, --upstream, --current, --candidate, --deps and a positive pair count")
