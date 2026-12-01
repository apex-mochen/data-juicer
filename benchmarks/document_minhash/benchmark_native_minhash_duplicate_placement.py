"""Measure how exact-duplicate placement affects native Ray MinHash."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ray_cpp_minhash_isolation import digest, run_recipe

SOURCE_URL = (
    "hf://datasets/HuggingFaceFW/fineweb@9bb295ddab0e05d785b879661af7260fed5140fc/" "sample/10BT/000_00000.parquet"
)
BANDS = 32
LAYOUTS = ("clustered-25pct", "clustered-75pct", "separated-75pct")


def download_documents(path):
    from datasets import load_dataset

    dataset = load_dataset("parquet", data_files=SOURCE_URL, split="train", streaming=True, columns=["id", "text"])
    rows = []
    seen = set()
    for row in dataset:
        text = row["text"]
        if text is None or len(text.strip()) < 128 or text in seen:
            continue
        seen.add(text)
        rows.append(row)
        if len(rows) == 6144:
            break
    if len(rows) != 6144:
        raise ValueError(f"Found only {len(rows)} qualifying documents in {SOURCE_URL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1024)


def write_input(paragraphs, layout, path):
    if layout == "unique":
        indices = np.arange(len(paragraphs))
    elif layout == "clustered-25pct":
        repeats = np.ones(6144, dtype=np.int64)
        repeats[:2048] = 2
        indices = np.repeat(np.arange(6144), repeats)
    elif layout == "clustered-75pct":
        indices = np.repeat(np.arange(2048), 4)
    else:
        indices = np.tile(np.arange(2048), 4)
    table = paragraphs.take(pa.array(indices))
    pq.write_table(table, path, row_group_size=1024)
    return {
        "input_sha256": digest(path)["sha256"],
        "rows": len(indices),
        "distinct_inputs": len(np.unique(indices)),
        "input_parquet_bytes": path.stat().st_size,
    }


def save(report, output):
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(args):
    args.output.mkdir(parents=True)
    args.bands = BANDS
    args.shuffle_checkpoint_rows = False
    if not args.input.exists():
        download_documents(args.input)
    paragraphs = pq.read_table(args.input, columns=["id", "text"])
    if len(paragraphs) != 6144 or len(set(paragraphs["text"].to_pylist())) != 6144:
        raise ValueError(f"Expected 6,144 distinct texts in {args.input}")
    checkouts = {"before": args.before, "after": args.after}
    output = args.output / "benchmark.json"
    report = {
        "source_url": SOURCE_URL,
        "source_sha256": digest(args.input)["sha256"],
        "ray_cpus": args.cpus,
        "pairs_per_layout": args.pairs,
        "bands": BANDS,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "layouts": {},
    }
    for layout in args.layouts:
        work = args.output / layout
        work.mkdir()
        source = work / "input.parquet"
        result = write_input(paragraphs, layout, source)
        result["runs"] = runs = {"before": [], "after": []}
        report["layouts"][layout] = result
        for pair in range(args.pairs):
            for arm in checkouts if pair % 2 == 0 else reversed(checkouts):
                session = work / f"{pair}-{arm}"
                run = run_recipe(args, checkouts[arm], session, source, [], False, allow_wrong_rows=True)
                if run["status"] != "ok":
                    raise RuntimeError(f"Unsuccessful recipe in {session}")
                del run["missing_full_records"], run["matches_full_record_oracle"]
                log = (session / "recipe.log").read_text(encoding="utf-8", errors="replace")
                run["band_pairs"] = int(re.search(r"value_cnt = (\d+)", log)[1])
                run["merge_seconds"] = float(re.search(r"merge time = ([\d.]+)", log)[1])
                runs[arm].append(run)
                save(report, output)
                print(layout, pair, arm, json.dumps(run), flush=True)
        result["matching_full_record_multisets"] = (
            len({run["retained_multiset_sha256"] for arm in runs.values() for run in arm}) == 1
        )
        result["medians"] = {
            arm: {key: median(run[key] for run in runs[arm]) for key in ("seconds", "band_pairs", "merge_seconds")}
            for arm in checkouts
        }
        result["paired_wall_deltas_seconds"] = [
            after["seconds"] - before["seconds"] for before, after in zip(runs["before"], runs["after"])
        ]
        save(report, output)
        print(layout, "result", result["matching_full_record_multisets"], result["medians"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "before", "after", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--layouts", choices=(*LAYOUTS, "unique"), nargs="+", default=LAYOUTS)
    parser.add_argument("--extra-pythonpath", type=lambda value: Path(value).resolve(), action="append", default=[])
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    options = parser.parse_args()
    if min(options.cpus, options.pairs) < 1:
        parser.error("--cpus and --pairs must be positive")
    main(options)
