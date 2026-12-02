"""Replay verified MinHash with more copies of real CC-News documents."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS = Path("benchmarks/document_minhash/quality-representative/ccnews/verified-pipeline")


def replicated_corpus(source, target, groups, copies):
    table = pq.read_table(source)
    index_col = table.schema.get_field_index("row_number")
    assert table["row_number"].to_pylist() == list(range(len(table)))
    rng = random.Random(20261202)
    anchors = rng.sample(range(len(table)), groups)
    additional = table.take(pa.array(anchors * copies, type=pa.int64()))
    index = pa.array(range(len(table), len(table) + len(additional)), type=table.schema.field(index_col).type)
    additional = additional.set_column(index_col, table.schema.field(index_col), index)
    pq.write_table(pa.concat_tables([table, additional]), target)
    return anchors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("optimized", type=Path)
    cli.add_argument("scored", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--pairs", type=int, default=3)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--groups", type=int, default=24)
    cli.add_argument("--copies", type=int, default=1024)
    args = cli.parse_args()
    sys.path.insert(0, str(args.baseline.resolve() / SCRIPTS))
    from replay import timed_run

    work = args.work.resolve()
    work.mkdir()
    heavy = work / "replicated.parquet"
    anchors = replicated_corpus(args.scored, heavy, args.groups, args.copies)
    roots = {"baseline": args.baseline.resolve(), "optimized": args.optimized.resolve()}
    env_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    extras = [path for path in env_paths if path and Path(path).resolve() not in roots.values()]
    receipt = {"anchor_rows": anchors, "copies_per_anchor": args.copies, "workers": args.workers, "workloads": {}}
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    for name, input_path in (("ccnews", args.scored.resolve()), ("ccnews_replicated", heavy)):
        directory = work / name
        directory.mkdir()
        with input_path.open("rb") as f:
            input_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        num_rows = pq.ParquetFile(input_path).metadata.num_rows
        runs = {label: [] for label in roots}
        expected_ids = None
        for pair in range(1, args.pairs + 1):
            order = ("baseline", "optimized") if pair % 2 else ("optimized", "baseline")
            for label in order:
                target = directory / f"{pair}-{label}"
                os.environ["PYTHONPATH"] = os.pathsep.join([str(roots[label]), *extras])
                ids, trial = timed_run(roots[label], input_path, target, args.workers, True)
                if expected_ids is None:
                    expected_ids = ids
                assert ids == expected_ids
                log = (target / "driver.log").read_text(encoding="utf-8", errors="replace")
                fast_path = re.search(r"MinHash reused an identical collision representative for (\d+) rows", log)
                assert bool(fast_path) == (label == "optimized")
                trial["coalesced_rows"] = int(fast_path.group(1)) if fast_path else 0
                runs[label].append(trial)
                print(name, pair, label, json.dumps(trial), flush=True)
        assert len({trial["sha256"] for trials in runs.values() for trial in trials}) == 1
        row_ids_digest = hashlib.sha256(json.dumps(expected_ids).encode()).hexdigest()
        if reference is not None:
            assert row_ids_digest == reference["selected_row_ids_sha256"]
        receipt["workloads"][name] = {
            "selected_row_ids_sha256": row_ids_digest,
            "input_rows": num_rows,
            "input_sha256": input_sha256,
            "runs": runs,
            "medians": {
                label: {
                    "session_seconds": median(t["seconds"] for t in trials),
                    "operator_seconds": median(t["operator_seconds"] for t in trials),
                    "rows_per_second": num_rows / median(t["seconds"] for t in trials),
                    "sampled_peak_tree_rss_mib": median(t["sampled_peak_tree_rss_mib"] for t in trials),
                }
                for label, trials in runs.items()
            },
        }
        (work / "results.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
