"""Measure isolated BTS merge phases in fresh worker processes."""

import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import psutil


def chained_parent_map(rows):
    rng = random.Random(741)
    ids = list(range(rows))
    rng.shuffle(ids)
    links = []
    for group in range(256):
        members = sorted(ids[group::256])
        links.extend(zip(members[1:], members))
    rng.shuffle(links)
    return dict(links)


def skewed_parent_map(rows, owned_percent, block_size):
    owned_rows = rows * owned_percent // 100
    graph = {}
    for index in range(owned_rows):
        block, offset = divmod(index, block_size)
        uid = (block * 4 + 4) * block_size + offset
        graph[uid] = uid % 67
    for index in range(rows - owned_rows):
        block, offset = divmod(index, block_size)
        group, partition = divmod(block, 3)
        uid = (group * 4 + partition + 1) * block_size + offset
        graph[uid] = uid % 67
    return graph


def worker(args):
    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import BATCH_SIZE, BTSUnionFind

    actor = BTSUnionFind(256, 1 if args.case == "exchange-one" else 4, 0, [], 20, 10)
    edges = []
    if args.case == "rebalance":
        actor.parent = chained_parent_map(args.rows)
        run = actor.rebalancing
    else:
        if args.owned_percent is None:
            actor.parent = {uid: uid % 67 for uid in range(67, args.rows + 67)}
        else:
            actor.parent = skewed_parent_map(args.rows, args.owned_percent, BATCH_SIZE)
        actor.old_parent = {uid: root for uid, root in actor.parent.items() if uid % 3}
        actor.set_edge_buffer = lambda uids, roots: edges.extend([uids, roots])
        run = actor.communication

    process = psutil.Process()
    before = process.memory_info().rss
    started = perf_counter()
    run()
    elapsed = perf_counter() - started
    if sys.platform == "win32":
        peak = process.memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    signature = hashlib.sha256()
    for graph in (actor.parent, actor.old_parent):
        signature.update(struct.pack("<q", len(graph)))
        for uid, root in graph.items():
            signature.update(struct.pack("<qq", uid, root))
    for edge in edges:
        signature.update(edge.tobytes())
    print(
        json.dumps(
            {
                "seconds": elapsed,
                "before_mib": before / 2**20,
                "peak_mib": peak / 2**20,
                "parent_rows": len(actor.parent),
                "previous_rows": len(actor.old_parent),
                "edge_rows": len(edges[0]) if edges else 0,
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
        "revisions": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for name, path in checkouts.items()
        },
        "cases": {},
    }
    cases = ("exchange-four", "exchange-one", "rebalance")
    if args.owned_percent is not None:
        report["owned_percent"] = args.owned_percent
        cases = ("exchange-four",)
    for case in cases:
        runs = {arm: [] for arm in checkouts}
        output = args.output / case
        output.mkdir()
        reference = None
        for pair in range(args.pairs):
            for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
                checkout = checkouts[arm]
                env = os.environ | {"PYTHONPATH": os.pathsep.join(str(p) for p in [checkout, *args.extra_pythonpath])}
                argv = [sys.executable, __file__, "--worker", "--case", case, "--rows", str(args.rows)]
                if args.owned_percent is not None:
                    argv.extend(["--owned-percent", str(args.owned_percent)])
                log = output / f"pair-{pair}-{arm}.log"
                with log.open("wb") as handle:
                    subprocess.run(argv, env=env, cwd=checkout, stdout=handle, stderr=subprocess.STDOUT, check=True)
                result = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                reference = result["sha256"] if reference is None else reference
                assert result["sha256"] == reference, (case, pair, arm)
                runs[arm].append(result)
                print(case, pair, arm, result, flush=True)
        report["cases"][case] = {
            "runs": runs,
            "medians": {
                arm: {key: median(run[key] for run in entries) for key in ("seconds", "before_mib", "peak_mib")}
                for arm, entries in runs.items()
            },
        }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--rows", type=int, default=400000)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--owned-percent", type=int, choices=range(101), metavar="0-100")
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case", choices=("exchange-four", "exchange-one", "rebalance"))
    args = parser.parse_args()
    if min(args.rows, args.pairs) < 1:
        parser.error("use positive --rows and --pairs")
    if args.worker and args.case is None:
        parser.error("provide --case for a worker")
    if args.worker and args.owned_percent is not None and args.case != "exchange-four":
        parser.error("--owned-percent selects the four-partition exchange")
    if not args.worker and any(getattr(args, name) is None for name in ("before", "after", "output")):
        parser.error("provide --before, --after and --output")
    worker(args) if args.worker else main(args)
