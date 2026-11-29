"""Replay CPU MinHash with natural documents and grouped long documents."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import MEASUREMENTS, digest, run


def grouped_documents(rows, group_size):
    domains = defaultdict(list)
    for row in rows:
        domains[row["domain"]].append(row)
    result = []
    for domain, records in domains.items():
        for start in range(0, len(records), group_size):
            text = "\n\n".join(row["text"] for row in records[start : start + group_size])
            result.append({"id": f"{domain}:{start}", "domain": domain, "text": text})
    result.extend({**row, "id": f"{row['id']}:copy"} for row in result[::19])
    return result


def main(args):
    args.output.mkdir(parents=True)
    checkouts = {"before": args.before, "after": args.after}
    source = pq.read_table(args.input)
    report = {
        "source_sha256": digest(args.input)["sha256"],
        "workers": args.workers,
        "tokenization": args.tokenization,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "workloads": {},
    }
    for group in args.groups:
        folder = args.output / f"group-{group}"
        folder.mkdir()
        table = source if group == 1 else pa.Table.from_pylist(grouped_documents(source.to_pylist(), group))
        input_path = args.input
        if group > 1:
            input_path = folder / "input.parquet"
            pq.write_table(table, input_path)
        runs = {arm: [] for arm in checkouts}
        expected = None
        for pair in range(args.pairs):
            for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
                sample = run(
                    checkouts[arm],
                    input_path,
                    folder / f"{pair}-{arm}",
                    args.workers,
                    len(table),
                    args.extra_pythonpath,
                    tokenization=args.tokenization,
                )
                exports = sample["retained"], sample["trace"]
                if expected is None:
                    expected = exports
                assert exports == expected, (group, pair, arm)
                runs[arm].append(sample)
                print(group, pair, arm, json.dumps(sample), flush=True)
        report["workloads"][str(group)] = {
            "input_rows": len(table),
            "median_chars": median(map(len, table["text"].to_pylist())),
            "input_sha256": digest(input_path)["sha256"],
            "medians": {
                arm: {key: median(sample[key] for sample in samples) for key in MEASUREMENTS}
                for arm, samples in runs.items()
            },
            "runs": runs,
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--tokenization", choices=("character", "punctuation", "space"), default="character")
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 32, 128])
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    main(parser.parse_args())
