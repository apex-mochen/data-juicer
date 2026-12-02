"""Run full CC-News CLI recipes on both sides of a real LSH layout crossover."""

import argparse
import json
import os
from pathlib import Path

from replay import checksum, timed_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("solver_results", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("prepared_input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    source = a.prepared_input.resolve()
    a.output.mkdir(parents=True)
    data = json.loads(a.solver_results.read_text(encoding="utf-8"))
    chosen = {}
    for t in data["rows"]:
        if (
            t["weights"] == [0.5, 0.5]
            and abs(t["offset"]) == 1e-9
            and 0.55 < t["root"] < 0.85
        ):
            chosen.setdefault((t["n"], t["root"]), []).append(t)
    pairs = {}
    for (n, root), cases in chosen.items():
        if len(cases) != 2 or cases[0]["baseline"] == cases[1]["baseline"]:
            continue
        if n not in pairs or abs(root - 0.7) < abs(pairs[n][0]["root"] - 0.7):
            pairs[n] = cases
    receipt = {"input": source.name, "input_sha256": checksum(source), "cases": []}
    search = [p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p]
    for n in (64, 256):
        cases = pairs[n]
        for side, case in zip(("below", "above"), cases):
            arms = {}
            order = (
                ("baseline", "candidate")
                if side == "below"
                else ("candidate", "baseline")
            )
            for arm in order:
                work = a.output / f"{n}-{side}-{arm}"
                arms[arm] = timed_run(
                    getattr(a, arm),
                    source,
                    work,
                    n,
                    2,
                    search,
                    threshold=case["threshold"],
                )
            for field in (
                "retained_rows",
                "output_sha256",
                "trace_sha256",
                "trace_rows",
            ):
                assert arms["baseline"][field] == arms["candidate"][field], (
                    case,
                    field,
                )
            receipt["cases"].append({"side": side, "case": case, "outputs": arms})
            print(
                n,
                side,
                case["threshold"],
                case["baseline"],
                arms["baseline"]["retained_rows"],
                flush=True,
            )
            (a.output / "results.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
