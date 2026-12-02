"""Check both released code paths on either side of actual LSH layout changes."""

import argparse
import ast
import collections
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import integrate, special
from scipy.optimize import brentq

MODULE = "data_juicer/ops/deduplicator/document_minhash_deduplicator.py"
BASE = "3ce7b1272c3d4434daeaece47e0f6f7e3bc271d4"
PR = "156076efe0a6ab07817d98310e9585db57ef309c"


def load_solver(repo, commit):
    source = subprocess.check_output(["git", "show", f"{commit}:{MODULE}"], cwd=repo)
    [solver] = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "optimal_param"
    ]
    calls = collections.Counter()

    class CountQuad:
        def quad(self, *args):
            calls["quad"] += 1
            return integrate.quad(*args)

    ns = {"integrate": CountQuad(), "np": np, "special": special}
    exec(compile(ast.Module(body=[solver], type_ignores=[]), commit, "exec"), ns)
    return ns["optimal_param"], calls


def scan(num_perm, weights):
    choices = np.array(
        [(b, r) for b in range(1, num_perm + 1) for r in range(1, num_perm // b + 1)]
    )
    bands, rows = choices.T
    shape = 1 / rows
    beta_normalizer = special.beta(shape, bands + 1) * shape

    def errors(t):
        log_power = rows * np.log(t)
        below = beta_normalizer * special.betainc(shape, bands + 1, np.exp(log_power))
        above = beta_normalizer * special.betainc(
            bands + 1, shape, -np.expm1(log_power)
        )
        return weights[0] * np.maximum(t - below, 0) + weights[1] * above

    samples = np.linspace(0.08, 0.97, 800)
    winners = [int(np.argmin(errors(t))) for t in samples]
    previous = set()
    for lo, hi, first, second in zip(
        samples[:-1], samples[1:], winners[:-1], winners[1:]
    ):
        if first == second or (first, second) in previous:
            continue
        previous.add((first, second))

        def difference(t):
            delta = errors(t)
            return delta[first] - delta[second]

        threshold = brentq(difference, lo, hi, xtol=1e-14)
        yield threshold, choices[first].tolist(), choices[second].tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    baseline, _ = load_solver(a.repo, BASE)
    candidate, calls = load_solver(a.repo, PR)
    results = []
    for n in (16, 64, 256):
        for weights in ((0.5, 0.5), (0.2, 0.8), (0.8, 0.2)):
            for t, first, second in scan(n, weights):
                for offset in (-5e-6, -1e-9, 0, 1e-9, 5e-6):
                    threshold = t + offset
                    before = baseline(threshold, n, *weights)
                    calls.clear()
                    after = candidate(threshold, n, *weights)
                    results.append(
                        dict(
                            n=n,
                            weights=weights,
                            root=t,
                            threshold=threshold,
                            offset=offset,
                            analytic_adjacent=[first, second],
                            baseline=before,
                            candidate=after,
                            quad_calls=calls["quad"],
                        )
                    )
        print(f"{n} permutations, cumulative checks {len(results)}", flush=True)
    mismatches = [x for x in results if x["baseline"] != x["candidate"]]
    report = dict(
        base=BASE,
        candidate=PR,
        total=len(results),
        combined_quad_fallback_count=sum(t["quad_calls"] > 0 for t in results),
        rows=results,
        mismatches=mismatches,
    )
    a.dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
