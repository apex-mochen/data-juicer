"""Collect the individual measurements from four isolated replay directories."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median

BASE = "be91476ecc6ad13e1d813dc302c8236e1da5a0c2"
RECOVERY = "b08991e6002507211edcefc37a726a75f7e5be88"
FINAL = "fe4f74a4066f184c1fc2d9420806061a9d2378f6"


def measurements(folder):
    data = json.loads((folder / "results.json").read_text())
    for record in (
        data["faults"]
        + data["controls"]
        + list(v for v in data.get("timeout_probe", {}).values() if isinstance(v, dict))
    ):
        lines = (
            (folder / record["session"] / "cli.log")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
        start, end = (
            next(datetime.fromisoformat(line[:23]) for line in lines if marker in line)
            for marker in ("Preparing process operators...", "Processing data with DAG monitoring...")
        )
        record["operator_setup_seconds"] = (end - start).total_seconds()
    return data


def summary(initial, extra, final, timeout):
    first, more, last, busy = map(measurements, (initial, extra, final, timeout))
    assert all(
        d["query_sha256"] == first["query_sha256"]
        and d["golden_output_sha256"] == first["golden_output_sha256"]
        for d in (more, last, busy)
    )
    measured = first["controls"][4:] + more["controls"]
    assert len(measured) == 8
    times = {}
    for mode in ("cold", "warm"):
        values = {}
        for project in ("baseline", "candidate"):
            records = [r for r in measured if r["session"].endswith(f"{project}-{mode}")]
            assert len(records) == 2
            values[project] = {
                "seconds": [r["seconds"] for r in records],
                "median_seconds": median(r["seconds"] for r in records),
                "operator_setup_seconds": [r["operator_setup_seconds"] for r in records],
            }
        values["change_in_throughput_percent"] = 100 * (
            values["baseline"]["median_seconds"] / values["candidate"]["median_seconds"] - 1
        )
        times[mode] = values
    return {
        "platform": "Windows 11, Python 3.12.14, Datasets 4.7.0, NumPy 2.2.6, PyArrow 26.0.1, filelock 4.3.1",
        "baseline": BASE,
        "initial_candidate": RECOVERY,
        "final_candidate": FINAL,
        **{
            k: first[k]
            for k in ("reference_sha256", "query_sha256", "rows", "reference_rows", "golden_output_sha256")
        },
        "initial_faults": first["faults"],
        "initial_healthy_pair_excluded_from_timing_due_to_concurrent_load": first["controls"][:4],
        "measured_healthy_controls": measured,
        "healthy_summary": times,
        "final_faults": last["faults"],
        "final_lock_timeout": busy["timeout_probe"],
        "successful_full_cli_exports": sum(
            len(d["faults"]) + len(d["controls"]) for d in (first, more, last, busy)
        )
        + 2,
        "intentionally_terminated_publishers": len(first["faults"]) + len(last["faults"]) + 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "extra", "final", "timeout", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(summary(args.initial, args.extra, args.final, args.timeout), indent=2) + "\n",
        encoding="utf-8",
    )
