"""Measure production BTS band-pair flush in fresh processes."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil


def fill_blocks(actor, rows, width, duplicate_percent, block_bytes):
    dtype = actor.hash_pair_dtype
    block_rows = block_bytes // dtype.itemsize
    unique_keys = rows - rows * duplicate_percent // 100
    for start in range(0, rows, block_rows):
        stop = min(start + block_rows, rows)
        ordinal = np.arange(start, stop, dtype=np.int64)
        key_ids = (ordinal * 15485863) % unique_keys
        block = np.empty(stop - start, dtype)
        raw_keys = block.view(np.uint8).reshape(stop - start, dtype.itemsize)[:, :width]
        raw_keys[:] = 0
        raw_keys[:, 3] = key_ids % 12
        scrambled = key_ids.astype(np.uint64) * np.uint64(11400714819323198485)
        raw_keys[:, 4:12] = scrambled.view(np.uint8).reshape(stop - start, 8)
        block["uid"] = rows // 2 - ordinal
        if stop - start == block_rows:
            actor.hash_pair_blocks.append(block)
        else:
            actor.hash_pair_current = block
            actor.hash_pair_current_size = len(block)


def worker(args):
    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        HASH_PAIR_BLOCK_BYTES,
        BTSUnionFind,
        _hash_pair_dtype,
    )

    actor = BTSUnionFind(256, 4, 0, [], 20, 10)
    actor.hash_pair_dtype = _hash_pair_dtype(args.width)
    fill_blocks(actor, args.rows, args.width, args.duplicate_percent, HASH_PAIR_BLOCK_BYTES)
    process = psutil.Process()
    before = process.memory_info().rss
    started = perf_counter()
    actor.flush_key_value_pairs()
    elapsed = perf_counter() - started
    if sys.platform == "win32":
        peak = process.memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    signature = hashlib.sha256()
    for uid, ancestor in actor.parent.items():
        signature.update(struct.pack("<qq", uid, ancestor))
    print(
        json.dumps(
            {
                "seconds": elapsed,
                "before_mib": before / 2**20,
                "peak_mib": peak / 2**20,
                "incremental_peak_mib": (peak - before) / 2**20,
                "parent_rows": len(actor.parent),
                "sha256": signature.hexdigest(),
            }
        ),
        flush=True,
    )


def main(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "rows": args.rows,
        "width": args.width,
        "duplicate_percent": args.duplicate_percent,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            checkout = checkouts[arm]
            env = os.environ | {"PYTHONPATH": os.pathsep.join(str(p) for p in [checkout, *args.extra_pythonpath])}
            argv = [
                sys.executable,
                __file__,
                "--worker",
                "--rows",
                str(args.rows),
                "--width",
                str(args.width),
                "--duplicate-percent",
                str(args.duplicate_percent),
            ]
            log = args.output / f"pair-{pair}-{arm}.log"
            with log.open("wb") as out:
                subprocess.run(argv, cwd=checkout, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
            result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
            signature = (result["parent_rows"], result["sha256"])
            expected = signature if expected is None else expected
            assert signature == expected, (pair, arm, signature, expected)
            assert result["parent_rows"] == args.rows * args.duplicate_percent // 100
            report["runs"][arm].append(result)
            print(pair, arm, result, flush=True)
    report["medians"] = {
        arm: {
            field: median(run[field] for run in runs)
            for field in ("seconds", "before_mib", "peak_mib", "incremental_peak_mib")
        }
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--rows", type=int, default=262144)
    parser.add_argument("--width", type=int, choices=(20, 36), default=36)
    parser.add_argument("--duplicate-percent", type=int, choices=(0, 50), default=0)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.rows < 2 or args.rows & (args.rows - 1) or args.pairs < 1:
        parser.error("use a power of two for --rows and positive --pairs")
    if not args.worker and any(getattr(args, name) is None for name in ("before", "after", "output")):
        parser.error("provide --before, --after and --output")
    worker(args) if args.worker else main(args)
