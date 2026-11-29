"""Measure per-document RSS and the exact actor messages from Ray CPU MinHash."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def worker(args):
    from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as mod

    messages = [None, None]

    def actor(index):
        def receive(pairs):
            messages[index] = [(key.hex(), uid) for key, uid in pairs]

        return SimpleNamespace(add_key_value_pairs=SimpleNamespace(remote=receive))

    op = mod.RayBTSMinhashDeduplicator(
        tokenization="character", window_size=10, num_permutations=128, jaccard_threshold=0.7
    )
    op.union_find_parallel_num = len(messages)
    op.union_find_list = [actor(index) for index in range(len(messages))]
    mod.ray = SimpleNamespace(get=lambda refs: refs)
    text = args.input.read_bytes().decode("utf-8")
    rows = pa.array([text])
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = perf_counter()
    op.calc_minhash(rows, [17])
    elapsed = perf_counter() - start
    if sys.platform == "win32":
        rss_peak = process.memory_info().peak_wset
    else:
        import resource

        rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss_peak *= 1024
    print(
        json.dumps(
            {
                "chars": len(text),
                "seconds": elapsed,
                "rss_before": rss_before,
                "peak_working_set": rss_peak,
                "bands_sha256": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
            }
        ),
        flush=True,
    )


def run(checkout, source, output, dependencies):
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *dependencies]),
        "PYTHONUTF8": "1",
    }
    command = [sys.executable, __file__, "--worker", "--input", str(source)]
    with output.open("wb") as log:
        response = subprocess.run(command, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if response.returncode:
            raise RuntimeError(f"MinHash worker failed. See {output}")
    result = json.loads(output.read_text(encoding="utf-8", errors="replace").splitlines()[-1])
    result["peak_rss_mib"] = result["peak_working_set"] / 2**20
    result["rss_before_mib"] = result["rss_before"] / 2**20
    return result


def main(args):
    args.output.mkdir(parents=True)
    text = "\n\n".join(pq.read_table(args.input, columns=["text"])["text"].to_pylist())
    if len(text) < max(args.sizes):
        raise ValueError("source corpus is shorter than the requested document")
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "python": sys.version.split()[0],
        "numpy": importlib.metadata.version("numpy"),
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "workloads": [],
    }
    cases = [(f"mixed-{size}", text[:size]) for size in args.sizes]
    size = max(args.sizes)
    cases.append((f"repeat-{size}", (text[:512] * ((size + 511) // 512))[:size]))
    for name, document in cases:
        folder = args.output / name
        folder.mkdir()
        source = folder / "text.txt"
        source.write_bytes(document.encode("utf-8"))
        expected = None
        runs = {arm: [] for arm in checkouts}
        for pair in range(args.pairs):
            for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
                result = run(checkouts[arm], source, folder / f"{pair}-{arm}.log", args.extra_pythonpath)
                if expected is None:
                    expected = result["bands_sha256"]
                assert result["bands_sha256"] == expected
                runs[arm].append(result)
                print(name, pair, arm, json.dumps(result), flush=True)
        report["workloads"].append(
            {
                "name": name,
                "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "runs": runs,
                "medians": {
                    arm: {
                        metric: median(run[metric] for run in results)
                        for metric in ("seconds", "peak_rss_mib", "rss_before_mib")
                    }
                    for arm, results in runs.items()
                },
            }
        )
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[65536, 524288, 2097152])
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--worker", action="store_true")
    options = parser.parse_args()
    required = ("input",) if options.worker else ("input", "output", "before", "after")
    if any(getattr(options, name) is None for name in required):
        parser.error("provide " + ", ".join(f"--{name}" for name in required))
    if options.pairs < 1 or min(options.sizes) < 10:
        parser.error("--pairs must be positive and document sizes must be at least ten characters")
    worker(options) if options.worker else main(options)
