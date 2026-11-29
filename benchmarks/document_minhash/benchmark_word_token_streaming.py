"""Replay standalone MinHash with long inputs and exact output comparison."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest


def corpus_text(source, limit):
    parts = []
    size = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["text"]):
        texts = batch.column(0).to_pylist()
        parts.extend(texts)
        size += sum(len(text) + 1 for text in texts)
        if size >= limit + 1:
            break
    text = " ".join(parts)
    if len(text) < limit:
        raise ValueError(f"Corpus only supplied {len(text)} characters.")
    return text[:limit]


def worker(args):
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
    from data_juicer.utils.constant import HashKeys

    with args.text.open(encoding="utf-8", newline="") as file:
        text = file.read(args.characters)
    assert len(text) == args.characters
    settings = dict(tokenization=args.mode, window_size=5, num_permutations=128, num_bands=16, num_rows_per_band=8)
    if args.operator == "ray":
        from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as ray_module

        bands = []

        def receive(keys, uids):
            assert uids.tolist() == [0] * len(keys)
            bands.extend(keys.view(f"V{keys.itemsize}").tolist())

        op = ray_module.RayBTSMinhashDeduplicator(**settings)
        op.union_find_parallel_num = 1
        op.empty_hash_table_id = 0
        op.empty_hash_value = bytes(4) + np.full(8, ray_module.MAX_HASH, dtype=np.uint32).tobytes()
        op.union_find_list = [SimpleNamespace(add_hash_pair_columns=SimpleNamespace(remote=receive))]
        ray_module.ray = SimpleNamespace(get=lambda refs: refs)
        text_array = pa.array([text])

        def compute():
            op.calc_minhash(text_array, [0])
            return bands

    else:
        op = DocumentMinhashDeduplicator(**settings)

        def compute():
            return op.compute_hash({"text": text})[HashKeys.minhash]

    proc = psutil.Process()
    before = proc.memory_info()
    start = perf_counter()
    bands = compute()
    seconds = perf_counter() - start
    after = proc.memory_info()
    report = {
        "seconds": seconds,
        "initial_rss_mib": before.rss / 2**20,
        "setup_peak_mib": before.peak_wset / 2**20,
        "peak_mib": after.peak_wset / 2**20,
        "above_initial_rss_mib": (after.peak_wset - before.rss) / 2**20,
        "band_sha256": hashlib.sha256(b"".join(bands)).hexdigest(),
    }
    print(json.dumps(report), flush=True)


def main(args):
    args.output.mkdir(parents=True)
    text = corpus_text(args.source, max(args.sizes))
    fixtures = {
        "space": args.output / "space.txt",
        "punctuation": args.output / "punctuation.txt",
    }
    fixtures["space"].write_text(text, encoding="utf-8", newline="")
    fixtures["punctuation"].write_text(text.replace(" ", "，"), encoding="utf-8", newline="")
    revisions = {"before": args.before, "after": args.after}
    report = {
        "source_sha256": digest(args.source)["sha256"],
        "fixture_sha256": {mode: digest(path)["sha256"] for mode, path in fixtures.items()},
        "window_size": 5,
        "num_permutations": 128,
        "operator": args.operator,
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in revisions.items()
        },
        "profiles": {},
    }
    for mode, fixture in fixtures.items():
        report["profiles"][mode] = {}
        for chars in args.sizes:
            runs = {name: [] for name in revisions}
            expected = None
            for pair in range(args.pairs):
                for arm in revisions if pair % 2 == 0 else reversed(revisions):
                    path = revisions[arm]
                    env = os.environ | {
                        "PYTHONPATH": os.pathsep.join(str(p) for p in [path, *args.extra_pythonpath]),
                        "PYTHONUTF8": "1",
                    }
                    command = [
                        sys.executable,
                        __file__,
                        "--worker",
                        "--mode",
                        mode,
                        "--text",
                        str(fixture),
                        "--characters",
                        str(chars),
                        "--operator",
                        args.operator,
                    ]
                    log = args.output / f"{mode}-{chars}-{pair}-{arm}.log"
                    with log.open("wb") as out:
                        subprocess.run(command, env=env, cwd=path, stdout=out, stderr=subprocess.STDOUT, check=True)
                    result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                    if expected is None:
                        expected = result["band_sha256"]
                    assert expected == result["band_sha256"], (mode, chars, pair, arm)
                    runs[arm].append(result)
                    print(mode, chars, pair, arm, round(result["seconds"], 4), round(result["peak_mib"], 2), flush=True)
            report["profiles"][mode][str(chars)] = {
                "runs": runs,
                "band_sha256": expected,
                "medians": {
                    arm: {
                        key: median(r[key] for r in samples) for key in ("seconds", "peak_mib", "above_initial_rss_mib")
                    }
                    for arm, samples in runs.items()
                },
            }
            (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("This benchmark reads the Windows peak working set counter.")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source", "output", "text"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--extra-pythonpath", type=lambda path: Path(path).resolve(), action="append", default=[])
    parser.add_argument("--sizes", type=int, nargs="+", default=[32768, 1048576, 4194304])
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=("space", "punctuation"))
    parser.add_argument("--operator", choices=("standalone", "ray"), default="standalone")
    parser.add_argument("--characters", type=int)
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        if any(getattr(options, name) is None for name in ("before", "after", "source", "output")):
            parser.error("provide --before, --after, --source and --output")
        if min(options.pairs, *options.sizes) < 1:
            parser.error("sizes and pairs must be positive")
        main(options)
