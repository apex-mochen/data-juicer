"""Verify output equivalence and summarize concurrent native MinHash replays."""

import argparse
import json
import re
from pathlib import Path
from statistics import median


def report(root, name):
    baseline = json.loads((root / name / "result.json").read_text(encoding="utf-8"))
    text = (root / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    (log_root,) = set(re.findall(r"Full logs are in (.+?)[\\/]ray-data", text))
    events = []
    for log in Path(log_root).glob("worker-*.out"):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MINHASH_ACTOR_METRIC "):
                events.append(json.loads(line.removeprefix("MINHASH_ACTOR_METRIC ")))
    workers = sorted({event["pid"] for event in events})
    assert len(workers) == 4
    assert sorted(event["rows"] for event in events) == [128] * 8
    timeline = [(event["start"], 1) for event in events]
    timeline += [(event["start"] + event["seconds"], -1) for event in events]
    active = concurrent = 0
    for _, change in sorted(timeline):
        active += change
        concurrent = max(concurrent, active)
    assert baseline["retained"] == 511
    baseline.update(
        actor_count=len(workers),
        max_concurrent_hash_calls=concurrent,
        peak_actor_bytes=max(event["peak_worker_bytes"] for event in events),
        actor_calls=events,
    )
    return baseline


def compare(root, target):
    receipt = {}
    for workload in ("ordinary", "outliers"):
        runs = {}
        signatures = {}
        for arm in ("before", "after"):
            runs[arm] = [report(root, f"{workload}-{pair}-{arm}") for pair in range(1, 4)]
            signatures[arm] = json.loads((root / f"signature-{workload}-{arm}.json").read_text(encoding="utf-8-sig"))
        assert signatures["before"] == signatures["after"], signatures
        for metric in ("rows_sha256", "ordered_sha256", "source_sha256", "text_characters"):
            assert len({trial[metric] for arm in runs.values() for trial in arm}) == 1, (workload, metric)
        for trials in runs.values():
            for trial in trials:
                assert trial["input_rows"] == 1024 and trial["dropped_distinct_ids"] == [394]
                assert trial["streaming_eligible_documents"] == (8 if workload == "outliers" else 0)
        metrics = {
            arm: {
                "peak_actor_mib": median(run["peak_actor_bytes"] for run in trials) / (1 << 20),
                "peak_process_tree_mib": median(run["peak_tree_rss_bytes"] for run in trials) / (1 << 20),
                "rows_per_second": median(run["input_rows"] / run["session_seconds"] for run in trials),
                "actor_time_seconds": median(event["seconds"] for run in trials for event in run["actor_calls"]),
            }
            for arm, trials in runs.items()
        }
        receipt[workload] = {"runs": runs, "medians": metrics, "unique_document_band_comparison": signatures}
        print(workload, json.dumps(metrics))
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    compare(args.root, args.output)
