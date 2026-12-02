"""Compare the real production solvers across LSH tuning parameters."""

import argparse
import ast
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy import integrate
from scipy.optimize import brentq

from data_juicer.ops.deduplicator.document_minhash_deduplicator import optimal_param

MODULE = "data_juicer/ops/deduplicator/document_minhash_deduplicator.py"


def load_solver(root):
    path = root / MODULE
    tree = ast.parse(path.read_text(encoding="utf-8"))
    [func] = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "optimal_param"]
    ns = {"integrate": integrate, "np": np}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), ns)
    return ns["optimal_param"]


def loss(threshold, bands, rows):
    def no_collision(s):
        return (1 - s**rows) ** bands

    fp = integrate.quad(lambda s: 1 - no_collision(s), 0, threshold)[0]
    fn = integrate.quad(no_collision, threshold, 1)[0]
    return (fp + fn) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = load_solver(args.baseline)
    candidates = list(
        itertools.product(
            (1, 8, 16, 32, 64, 128, 256, 512),
            (0.0, 0.01, 0.05, 0.125, 0.2, 1 / 3, 0.45, 0.5, 0.69, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0),
            ((0.5, 0.5), (0.2, 0.8), (0.8, 0.2)),
        )
    )
    candidates += list(itertools.product((1024, 4096), (0.25, 0.7, 0.95, 0.99), ((0.5, 0.5),)))
    candidates += list(itertools.product((2, 32), (0.0, 0.7, 1.0), ((0.0, 1.0), (1.0, 0.0))))
    boundary = brentq(lambda t: loss(t, 1, 1) - loss(t, 2, 1), 0, 1)
    candidates += [(2, boundary + step, (0.5, 0.5)) for step in (-1e-10, 0.0, 1e-10)]
    rows = []
    for n, threshold, (fp, fn) in candidates:
        before = baseline(threshold, n, fp, fn)
        after = optimal_param(threshold, n, fp, fn)
        rows.append(
            {"num_perm": n, "threshold": threshold, "weights": [fp, fn], "baseline": before, "candidate": after}
        )
        if before != after:
            print("LAYOUT_MISMATCH", rows[-1], flush=True)
    drift = [item for item in rows if item["baseline"] != item["candidate"]]
    if drift:
        args.output.write_text(json.dumps({"cases": rows, "mismatches": drift}, indent=2) + "\n")
        raise SystemExit(f"{len(drift)} layouts differed")
    timing = {}
    for n in (128, 256, 1024, 4096):
        durations = {"baseline": [], "candidate": []}
        for _ in range(5):
            for key, solve in (("baseline", baseline), ("candidate", optimal_param)):
                start = perf_counter()
                assert solve(0.7, n) == next(
                    item["baseline"] for item in rows if item["num_perm"] == n and item["threshold"] == 0.7
                )
                durations[key].append(perf_counter() - start)
        timing[n] = {**durations, "median": {name: median(runs) for name, runs in durations.items()}}
    args.output.write_text(json.dumps({"cases": rows, "mismatches": drift, "timing_seconds": timing}, indent=2) + "\n")
    print(json.dumps({"compared": len(rows), "medians": {key: value["median"] for key, value in timing.items()}}))


if __name__ == "__main__":
    main()
