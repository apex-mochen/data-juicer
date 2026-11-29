"""Verify cross-job reuse of the Arrow MinHash cache on the existing quarter-scale input."""

import argparse
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_multilingual import run


def compare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = args.input.resolve(strict=True)
    row_count = pq.read_metadata(source).num_rows
    results = {"rows": row_count, "workers": args.workers, "variants": {}}
    expected = None
    for name, checkout in (("original_pr", args.before), ("stable_cache", args.after)):
        checkout = checkout.resolve(strict=True)
        directory = output / name
        directory.mkdir()
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        results["variants"][name] = {"revision": revision}
        files = set()
        for case in ("first_job", "second_job"):
            job = directory / case
            result = run(checkout, source, job, args.workers, row_count, args.extra_pythonpath, use_cache=True)
            cached = {str(path.relative_to(directory)) for path in directory.rglob("cache-*.arrow")}
            result["new_arrow_cache_files"] = sorted(cached - files)
            files = cached
            fingerprints = (result["retained"], result["trace"])
            if expected is None:
                expected = fingerprints
            assert fingerprints == expected, (name, case)
            results["variants"][name][case] = result
            print(name, case, json.dumps(result), flush=True)
    original = results["variants"]["original_pr"]
    fixed = results["variants"]["stable_cache"]
    assert original["first_job"]["new_arrow_cache_files"] and original["second_job"]["new_arrow_cache_files"]
    assert fixed["first_job"]["new_arrow_cache_files"] and not fixed["second_job"]["new_arrow_cache_files"]
    (output / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    compare(parser.parse_args())
