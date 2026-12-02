"""Summarize stable digests, stage timings, and approximate shard load for the CC-News replay."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import pyarrow.parquet as pq


def arm_summary(run):
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    selected = result.pop("selected_row_numbers")
    result["ordered_rows_sha256"] = {
        arm: hashlib.sha256(json.dumps(ids).encode()).hexdigest() for arm, ids in selected.items()
    }
    result["row_sets_sha256"] = {
        arm: hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest() for arm, ids in selected.items()
    }
    assert len({result["row_sets_sha256"][arm] for arm in ("quality", "presort", "materialized")}) == 1
    assert result["ordered_rows_sha256"]["presort"] == result["ordered_rows_sha256"]["materialized"]
    assert result["ordered_rows_sha256"]["quality"] != result["ordered_rows_sha256"]["presort"]
    result["median_operator_seconds"] = {
        arm: {op: median(trial["operator_seconds"][op] for trial in trials) for op in trials[0]["operator_seconds"]}
        for arm, trials in result["runs"].items()
    }
    result["estimated_words_per_contiguous_worker"] = {}
    for name in ("input", "physical-score-order"):
        counts = pq.read_table(run / f"{name}.parquet", columns=["token_count"])["token_count"].to_pylist()
        block, extra = divmod(len(counts), result["workers"])
        assert not extra
        totals = [sum(counts[i : i + block]) for i in range(0, len(counts), block)]
        result["estimated_words_per_contiguous_worker"][name] = {
            "totals": totals,
            "max_over_average": max(totals) / mean(totals),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(arm_summary(args.run), indent=2) + "\n", encoding="utf-8")
