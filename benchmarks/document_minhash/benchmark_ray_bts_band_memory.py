"""Measure the CPU band producer with prepared MinHash signatures on Windows."""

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


def worker(rows, partitions):
    from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as mod

    # Prepared signatures and local capture isolate packing and routing.
    signatures = np.random.default_rng(472).integers(0, 2**32, size=(1024, 256), dtype=np.uint32)
    signatures[0, 1] = 0
    texts = pa.array(["" if index % 127 == 0 else "one prepared document" for index in range(rows)])
    values = (signatures[index % len(signatures)] for index in range(rows))
    mod._minhash_values_from_tokens = lambda *_args, **_kwargs: next(values)
    op = mod.RayBTSMinhashDeduplicator(
        tokenization="character", window_size=10, num_permutations=256, num_bands=64, num_rows_per_band=4
    )
    op.union_find_parallel_num = partitions
    op.empty_hash_value = bytes(4) + np.full(4, np.iinfo(np.uint32).max, dtype=np.uint32).tobytes()
    op.empty_hash_table_id = int(np.iinfo(np.uint32).max) % partitions
    captured = {}

    def actor(owner):
        def receive(*arrays):
            assert owner not in captured
            captured[owner] = arrays

        method = SimpleNamespace(remote=receive)
        return SimpleNamespace(add_key_value_pairs=method, add_hash_pair_columns=method)

    op.union_find_list = [actor(owner) for owner in range(partitions)]
    mod.ray = SimpleNamespace(get=lambda refs: refs)
    proc = psutil.Process()
    start_memory = proc.memory_info()
    started = perf_counter()
    op.calc_minhash(texts, range(0, rows * 13, 13))
    seconds = perf_counter() - started
    final_memory = proc.memory_info()

    results = {}
    for owner, payload in sorted(captured.items()):
        key_hash, uid_hash = hashlib.sha256(), hashlib.sha256()
        if len(payload) == 1:
            pairs = payload[0]
            for offset in range(0, len(pairs), 8192):
                block = pairs[offset : offset + 8192]
                key_hash.update(b"".join(key for key, _uid in block))
                uid_hash.update(np.fromiter((uid for _key, uid in block), dtype=np.int64).tobytes())
            length = len(pairs)
        else:
            keys, uids = payload
            key_hash.update(keys.tobytes())
            uid_hash.update(uids.tobytes())
            length = len(keys)
        results[str(owner)] = [length, key_hash.hexdigest(), uid_hash.hexdigest()]
    empty_rows = (rows + 126) // 127
    assert sum(entry[0] for entry in results.values()) == (rows - empty_rows) * 64 + empty_rows
    print(
        json.dumps(
            {
                "seconds": seconds,
                "initial_rss_mib": start_memory.rss / 2**20,
                "setup_peak_mib": start_memory.peak_wset / 2**20,
                "total_peak_mib": final_memory.peak_wset / 2**20,
                "end_rss_mib": final_memory.rss / 2**20,
                "partitions": results,
            }
        ),
        flush=True,
    )


def replay(args):
    args.output.mkdir(parents=True)
    arms = {"before": args.before, "after": args.after}
    report = {
        "partitions": args.partitions,
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in arms.items()
        },
        "profiles": {},
    }
    for rows in args.rows:
        runs = {name: [] for name in arms}
        expected = None
        for pair in range(args.pairs):
            for name in arms if pair % 2 == 0 else reversed(arms):
                checkout = arms[name]
                env = os.environ | {
                    "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
                    "PYTHONUTF8": "1",
                }
                command = [sys.executable, __file__, "--worker", str(rows), "--partitions", str(args.partitions)]
                log = args.output / f"{rows}-{pair}-{name}.log"
                with log.open("wb") as out:
                    subprocess.run(command, env=env, cwd=checkout, stdout=out, stderr=subprocess.STDOUT, check=True)
                result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                observed = result.pop("partitions")
                expected = observed if expected is None else expected
                assert observed == expected, (rows, pair, name)
                result["above_initial_rss_mib"] = result["total_peak_mib"] - result["initial_rss_mib"]
                runs[name].append(result)
                print(rows, pair, name, {k: round(v, 4) for k, v in result.items()}, flush=True)
        report["profiles"][str(rows)] = {
            "partition_checksums": expected,
            "runs": runs,
            "medians": {
                name: {key: median(result[key] for result in samples) for key in samples[0]}
                for name, samples in runs.items()
            },
        }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("This benchmark reads the Windows peak working set counter.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 65536])
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--extra-pythonpath", type=lambda path: Path(path).resolve(), action="append", default=[])
    options = parser.parse_args()
    if options.worker is not None:
        worker(options.worker, options.partitions)
    else:
        if any(getattr(options, name) is None for name in ("before", "after", "output")):
            parser.error("provide --before, --after and --output")
        if min(options.pairs, options.partitions, *options.rows) < 1:
            parser.error("numeric arguments must be positive")
        replay(options)
