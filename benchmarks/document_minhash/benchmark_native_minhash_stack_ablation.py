"""Measure native MinHash checkpoint safety and exact reuse on the same input."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import median

from benchmark_ray_cpp_minhash_isolation import digest, make_recipe_input, run_recipe


def main(args):
    args.output.mkdir(parents=True)
    args.bands = 8
    args.shuffle_checkpoint_rows = False
    source = args.output / "input.parquet"
    expected = make_recipe_input(source, documents=32768, attachment_bytes=1024)
    checkouts = {"upstream": args.upstream, "checkpoint": args.checkpoint, "reuse": args.reuse}
    order = list(checkouts)
    report = {
        "input_rows": 131072,
        "input_sha256": digest(source)["sha256"],
        "expected_rows": len(expected),
        "ray_cpus": args.cpus,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in order},
    }
    filename = args.output / "benchmark.json"
    for round_index in range(len(order)):
        for arm in order[round_index:] + order[:round_index]:
            work = args.output / f"{round_index}-{arm}"
            run = run_recipe(args, checkouts[arm], work, source, expected, chained=False)
            log = (work / "recipe.log").read_text(encoding="utf-8", errors="replace")
            run["band_pairs"] = int(re.search(r"value_cnt = (\d+)", log)[1])
            report["runs"][arm].append(run)
            filename.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(round_index, arm, json.dumps(run), flush=True)
    report["medians"] = {
        arm: {
            "seconds": median(run["seconds"] for run in runs),
            "band_pairs": median(run["band_pairs"] for run in runs),
        }
        for arm, runs in report["runs"].items()
    }
    filename.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "checkpoint", "reuse", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--extra-pythonpath", type=lambda value: Path(value).resolve(), action="append", default=[])
    options = parser.parse_args()
    main(options)
