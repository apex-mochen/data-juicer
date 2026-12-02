"""Compare the native MinHash recipe on a workload that filters to zero or retains 1,024 rows."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def main(before, after, work, pairs):
    work.mkdir()
    child_script = Path(__file__).with_name("recipe_replay.py")
    results = []
    healthy_reference = None
    for empty in (True, False):
        for round_index in range(pairs):
            arms = (("before", before), ("after", after))
            if round_index % 2:
                arms = tuple(reversed(arms))
            for arm, checkout in arms:
                case = work / f"{'empty' if empty else 'nonempty'}-{round_index}-{arm}"
                command = [sys.executable, str(child_script), str(case)]
                if empty:
                    command.append("--empty")
                deps = os.environ.get("PYTHONPATH", "")
                path = os.pathsep.join(filter(None, (str(checkout), deps)))
                started = perf_counter()
                with case.with_suffix(".log").open("wb") as logfile:
                    process = subprocess.run(
                        command,
                        cwd=checkout,
                        env=dict(os.environ, PYTHONPATH=path),
                        stdout=logfile,
                        stderr=subprocess.STDOUT,
                    )
                record = {"round": round_index, "arm": arm, "empty": empty, "seconds": perf_counter() - started}
                log = case.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                if empty and arm == "before":
                    assert process.returncode and "FileNotFoundError" in log, case
                    assert not (case / "retained.parquet").exists(), case
                    record["outcome"] = "missing_internal_checkpoint"
                else:
                    assert process.returncode == 0, case
                    line = next(line for line in log.splitlines() if line.startswith("NATIVE_EMPTY_REPLAY "))
                    export = json.loads(line.split(" ", 1)[1])
                    if empty:
                        assert export["retained"] == 0 and export["files"] == 1, case
                    else:
                        if healthy_reference is None:
                            healthy_reference = export["raw_read_order_sha256"]
                        record["read_order_matches_first_session"] = (
                            export["raw_read_order_sha256"] == healthy_reference
                        )
                    record["outcome"] = "valid_parquet"
                    record.update(export)
                results.append(record)
                (work / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
                print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    main(args.before.resolve(), args.after.resolve(), args.work.resolve(), args.pairs)
