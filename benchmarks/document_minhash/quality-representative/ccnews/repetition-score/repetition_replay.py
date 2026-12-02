"""Compare two end-to-end CC-News recipes using Data-Juicer's repetition score."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

STATS = "__dj__stats__"
METRIC = "word_rep_ratio"


def replay(checkout, source, work, policy, workers):
    work.mkdir()
    out = work / "output.parquet"
    ops = [{"word_repetition_filter": {"rep_len": 5, "min_ratio": 0.0, "max_ratio": 1.0}}]
    key = f"{STATS}.{METRIC}"
    grouping = {"num_permutations": 256, "num_bands": 32, "num_rows_per_band": 8, "window_size": 5}
    if policy == "cluster_min":
        grouping.update(representative_score_key=key, representative_score_order="min")
    elif policy == "presort_min":
        ops.append({"topk_specified_field_selector": {"field_key": key, "top_ratio": 1.0, "reverse": False}})
    ops.append({"document_minhash_deduplicator": grouping})
    recipe = {
        "project_name": "ccnews-repetition-selection",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": out.as_posix(),
        "export_type": "parquet",
        "keep_stats_in_res_ds": True,
        "np": workers,
        "work_dir": (work / "op").as_posix(),
        "use_cache": False,
        "open_tracer": False,
        "process": ops,
    }
    config = work / "recipe.json"
    config.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    log = work / "driver.log"
    with log.open("wb") as stream:
        start = perf_counter()
        subprocess.run(
            [sys.executable, "tools/process_data.py", "--config", str(config)],
            cwd=checkout,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
        seconds = perf_counter() - start

    result = pq.read_table(out)
    selected = result["row_number"].to_pylist()
    scores = result[STATS].combine_chunks().field(METRIC).to_pylist()
    rows_by_id = dict(zip(selected, scores))
    assert len(rows_by_id) == len(selected)
    if policy == "presort_min":
        assert selected == sorted(selected, key=lambda i: (rows_by_id[i], i))
    else:
        assert selected == sorted(selected)
    stages = dict(re.findall(r"OP \[([^\]]+)\] Done in ([0-9.]+)s", log.read_text(encoding="utf-8")))
    assert set(stages) == {next(iter(entry)) for entry in ops}
    with out.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return rows_by_id, {
        "seconds": seconds,
        "operator_seconds": {op: float(value) for op, value in stages.items()},
        "parquet_sha256": digest,
        "retained": len(selected),
        "mean_word_rep_ratio": mean(scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    source = work / "input.parquet"
    corpus = pq.read_table(args.source, columns=["text", "url", "domain", "date"])
    pq.write_table(corpus.append_column("row_number", pa.array(range(len(corpus)), type=pa.int64())), source)
    policies = ("cluster_min", "presort_min")
    runs = {arm: [] for arm in policies}
    row_scores, baseline = replay(args.checkout.resolve(), source, work / "baseline", "baseline", args.workers)
    print("baseline", json.dumps(baseline), flush=True)
    expected = None
    for pair in range(1, args.pairs + 1):
        for policy in policies if pair % 2 else policies[::-1]:
            rows, result = replay(args.checkout.resolve(), source, work / f"{pair}-{policy}", policy, args.workers)
            if expected is None:
                expected = rows
            assert len(row_scores) == len(rows)
            assert rows == expected
            runs[policy].append(result)
            print(pair, policy, json.dumps(result), flush=True)
    for repeats in runs.values():
        assert len({entry["parquet_sha256"] for entry in repeats}) == 1
    with args.source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {
        "source_sha256": digest,
        "input_rows": len(corpus),
        "workers": args.workers,
        "changed_representatives_vs_earliest": len(expected.keys() - row_scores.keys()),
        "baseline": baseline,
        "runs": runs,
        "median_rows_per_second": {
            arm: len(corpus) / median(x["seconds"] for x in values) for arm, values in runs.items()
        },
    }
    (work / "results.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
