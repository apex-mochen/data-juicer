"""Measure the production Ray MinHash filter against prepared duplicate actors."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa


def worker(args):
    import ray

    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        BATCH_SIZE,
        BTSUnionFind,
        RayBTSMinhashDeduplicator,
    )
    from data_juicer.utils.constant import HashKeys

    uid_start = -2011
    owners = 4

    @ray.remote(num_cpus=0)
    class PreparedUnionFind(BTSUnionFind):
        def __init__(self, owner):
            super().__init__(256, owners, owner, [], 20, 10)
            self.parent = {
                uid
                for uid in range(uid_start, uid_start + args.rows)
                if uid % 3 == 0 and uid // BATCH_SIZE % owners == owner
            }

        def ready(self):
            return len(self.parent)

    ray.init(address="local", num_cpus=4, include_dashboard=False, object_store_memory=256 << 20, logging_level="ERROR")
    try:
        operator = RayBTSMinhashDeduplicator(tokenization="character", union_find_parallel_num=owners)
        operator.union_find_parallel_num = owners
        operator.union_find_list = [PreparedUnionFind.remote(owner) for owner in range(owners)]
        duplicate_count = sum(ray.get([actor.ready.remote() for actor in operator.union_find_list]))
        sequential = np.arange(uid_start, uid_start + args.rows, dtype=np.int64)
        shuffled = np.random.default_rng(741).permutation(sequential)
        row_ids = np.arange(args.rows, dtype=np.int64)
        profiles = [("consecutive", sequential), ("shuffled", shuffled)]
        if args.reverse_profiles:
            profiles.reverse()
        tables = {}
        for name, uids in profiles:
            table = pa.table({"row": row_ids, "value": uids * 7, HashKeys.uid: uids})
            tables[name] = [table.slice(offset, args.batch_size) for offset in range(0, args.rows, args.batch_size)]

        timings = {name: [] for name, _ in profiles}
        final_outputs = {}
        for repeat in range(args.repeats):
            for name, uids in profiles if repeat % 2 == 0 else reversed(profiles):
                started = perf_counter()
                retained = pa.concat_tables([operator.filter_with_union_find(batch) for batch in tables[name]])
                timings[name].append(perf_counter() - started)
                assert retained.num_rows == args.rows - duplicate_count
                keep = uids % 3 != 0
                np.testing.assert_array_equal(retained["row"].to_numpy(), row_ids[keep])
                np.testing.assert_array_equal(retained["value"].to_numpy(), (uids * 7)[keep])
                final_outputs[name] = retained

        results = {}
        for name, retained in final_outputs.items():
            with pa.BufferOutputStream() as sink:
                with pa.ipc.new_stream(sink, retained.schema) as writer:
                    writer.write_table(retained.combine_chunks())
                signature = hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()
            results[name] = {"seconds": timings[name], "retained_rows": retained.num_rows, "sha256": signature}
    finally:
        ray.shutdown()
    print(json.dumps(results), flush=True)


def main(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    report = {
        "input_rows": args.rows,
        "batch_size": args.batch_size,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for arm, path in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
    }
    expected = None
    for pair in range(args.pairs):
        for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
            checkout = checkouts[arm]
            folder = args.output / f"pair-{pair}-{arm}"
            folder.mkdir()
            env = os.environ | {
                "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
                "RAY_TMPDIR": str(folder),
            }
            command = [
                sys.executable,
                __file__,
                "--worker",
                "--rows",
                str(args.rows),
                "--batch-size",
                str(args.batch_size),
                "--repeats",
                str(args.repeats),
            ]
            if pair % 2:
                command.append("--reverse-profiles")
            log = folder / "worker.log"
            with log.open("wb") as stream:
                subprocess.run(command, env=env, cwd=checkout, stdout=stream, stderr=subprocess.STDOUT, check=True)
            result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
            signature = {name: (profile["retained_rows"], profile["sha256"]) for name, profile in result.items()}
            expected = signature if expected is None else expected
            assert signature == expected, (pair, arm)
            report["runs"][arm].append(result)
            print(pair, arm, {name: median(profile["seconds"]) for name, profile in result.items()}, flush=True)
    report["medians"] = {
        arm: {name: median(median(run[name]["seconds"]) for run in runs) for name in ("consecutive", "shuffled")}
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--rows", type=int, default=262144)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--extra-pythonpath", action="append", default=[], type=Path)
    parser.add_argument("--reverse-profiles", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if min(args.rows, args.batch_size, args.pairs, args.repeats) < 1:
        parser.error("use positive row, batch, pair and repeat counts")
    if not args.worker and any(getattr(args, name) is None for name in ("before", "after", "output")):
        parser.error("provide --before, --after and --output")
    worker(args) if args.worker else main(args)
