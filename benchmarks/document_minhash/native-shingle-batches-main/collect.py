"""Summarize alternating replay pairs and check full-record and band equivalence."""

import argparse
import json
import re
from pathlib import Path
from statistics import median


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def actor_log_events(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    (log_root,) = set(re.findall(r"Full logs are in (.+?)[\\/]ray-data", text))
    events = []
    for name in Path(log_root).glob("worker-*.out"):
        for line in name.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MINHASH_ACTOR_METRIC "):
                events.append(json.loads(line.removeprefix("MINHASH_ACTOR_METRIC ")))
    assert len({item["pid"] for item in events}) == 1
    return events


def full_runs(root, workload, pairs):
    runs = {"before": [], "after": []}
    for pair in range(1, pairs + 1):
        for side in runs:
            name = f"full2-{workload}-{pair}-{side}"
            run = json_file(root / name / "result.json")
            events = actor_log_events(root / f"{name}.log")
            assert sum(event["rows"] for event in events) == run["input_rows"]
            assert run["retained"] == 128
            runs[side].append(
                {
                    **run,
                    "pair": pair,
                    "peak_worker_bytes": max(event["peak_worker_bytes"] for event in events),
                    "actor_batch_rows": [event["rows"] for event in events],
                    "actor_batch_seconds": [event["seconds"] for event in events],
                }
            )
    assert len({run["rows_sha256"] for arm in runs.values() for run in arm}) == 1
    assert len({run["ordered_sha256"] for arm in runs.values() for run in arm}) == 1
    return {
        "runs": runs,
        "median": {
            side: {
                "peak_worker_mib": median(run["peak_worker_bytes"] for run in arm) / (1 << 20),
                "session_rows_per_second": median(run["input_rows"] / run["session_seconds"] for run in arm),
                "session_seconds": median(run["session_seconds"] for run in arm),
            }
            for side, arm in runs.items()
        },
    }


def isolated_runs(root, workload, pairs):
    arms = {}
    for side in ("before", "after"):
        arm = [json_file(root / f"iso2-{workload}-{i}-{side}" / "result.json") for i in range(1, pairs + 1)]
        arms[side] = {
            "runs": arm,
            "median_peak_mib": median(run["peak_worker_bytes"] for run in arm) / (1 << 20),
            "median_seconds": median(run["seconds"] for run in arm),
        }
    assert len({run["sha256"] for arm in arms.values() for run in arm["runs"]}) == 1
    return arms


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=3)
    args = p.parse_args()
    report = {
        workload: {
            "full": full_runs(args.root, workload, args.pairs),
            "isolated": isolated_runs(args.root, workload, args.pairs),
        }
        for workload in ("short", "medium", "long")
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
