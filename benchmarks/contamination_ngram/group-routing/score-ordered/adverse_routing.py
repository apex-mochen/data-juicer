"""Exercise score-ordered review groups with retried IDs and complete CLI validation."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq


ROWS = 16_384
BATCH = 2_048
SHARD = 8_192
GROUP = 4_096
BUDGET = 319
LAYOUTS = ("one", "absent31", "skew32", "even32")
TOOL = Path("tools/postprocess/contamination_review.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups(layout):
    return ["group-%02d" % i for i in range(1 if layout == "one" else 32)]


def fixture(root, layout):
    folder = root / layout
    folder.mkdir(parents=True, exist_ok=True)
    names = groups(layout)
    rows = []
    for i in range(ROWS):
        if layout == "even32":
            k = i % 32
        elif layout == "skew32" and i % 64 == 0:
            k = 1 + (i // 64) % 31
        else:
            k = 0
        # Both adjacent retries and later reappearances across shards.
        source = i - 1 if i > 0 and i % 11 == 0 else i
        rows.append(
            {
                "id": "doc-%04d" % (source % 997),
                "occurrence": i,
                "domain": names[k],
                "__dj__stats__": {
                    "contamination_ratio": 0.5 + (i + 1) / (4 * ROWS),
                    "contamination_ngram_count": i % 17,
                },
            }
        )
    paths = []
    for i in range(0, ROWS, SHARD):
        path = folder / f"part-{i // SHARD}.parquet"
        pq.write_table(
            pa.Table.from_pylist(rows[i : i + SHARD]), path, row_group_size=GROUP
        )
        paths.append(path)

    # Every score is unique and strictly increasing. Reversing the fixture is
    # an independent full ranking, including the representative for each ID.
    by_id, by_group = {}, {}
    for row in reversed(rows):
        by_id.setdefault(row["id"], row)
        by_group.setdefault(row["domain"], row)
    reasons = defaultdict(list)
    kept = {}

    def reason(kind, name, row):
        i = row["occurrence"]
        return {
            "kind": kind,
            "name": name,
            "shard": i // SHARD,
            "row_group": (i % SHARD) // GROUP,
            "row": i % GROUP,
        }

    for name in names:
        if name in by_group:
            best = by_group[name]
            identity = best["id"]
            if (
                identity not in kept
                or kept[identity]["occurrence"] < best["occurrence"]
            ):
                kept[identity] = best
            reasons[identity].append(reason("group", name, best))
    for identity, row in by_id.items():
        if len(kept) == BUDGET:
            break
        if identity not in kept:
            kept[identity] = row
            reasons[identity].append(reason("global", None, row))
    ordered = sorted(kept.values(), key=lambda row: row["occurrence"], reverse=True)
    expected = [dict(r, selection_reasons=reasons[r["id"]]) for r in ordered]
    (folder / "expected.json").write_text(json.dumps(expected, separators=(",", ":")))
    return {
        "input_rows": ROWS,
        "unique_ids": len(by_id),
        "retries": ROWS - len(by_id),
        "group_counts": dict(Counter(r["domain"] for r in rows)),
        "retained": len(ordered),
        "fixture_sha256": [digest(p) for p in paths],
        "expected_sha256": digest(folder / "expected.json"),
    }


def run_cell(root, layout, module_path):
    spec = importlib.util.spec_from_file_location("adverse_review", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    emitted = Counter()
    by_group = Counter()
    scan = mod._scan_scores

    def counted(*args, **kwargs):
        for key, priority, item in scan(*args, **kwargs):
            if isinstance(key, tuple) and key[0] == "group":
                batch = (
                    item.shard * SHARD + item.row_group * GROUP + item.row
                ) // BATCH
                emitted[batch] += 1
                by_group[batch, key[1]] += 1
            yield key, priority, item

    mod._scan_scores = counted
    folder = root / layout
    out = folder / "observed.parquet"
    sys.argv = [
        str(module_path),
        "--shards",
        *map(str, sorted(folder.glob("part-*.parquet"))),
        "--output",
        str(out),
        "--budget",
        str(BUDGET),
        "--batch-size",
        str(BATCH),
        "--threshold",
        "0.5",
        "--unique-id-key",
        "id",
        "--group-key",
        "domain",
        "--explain-selection",
    ]
    for name in groups(layout):
        sys.argv += ["--reserve-group", name, "1"]
    with redirect_stdout(sys.stderr):
        mod.main()
    observed = pq.read_table(out).to_pylist()
    expected = json.loads((folder / "expected.json").read_text())
    if observed != expected or len(observed) != BUDGET:
        raise ValueError(
            "rows, representatives, order or per-slot selection reasons differ from the full ranking"
        )
    if os.name == "nt":
        import psutil

        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    return {
        "rows": len(observed),
        "queue_file_sha256": digest(out),
        "group_candidates_by_batch": [emitted[i] for i in range(ROWS // BATCH)],
        "max_candidates_per_group_per_batch": max(by_group.values(), default=0),
        "peak_process_rss_bytes": peak,
        "source_sha256": digest(module_path),
    }


def main(args):
    folder = args.work.resolve()
    if args.cell is not None:
        print(json.dumps(run_cell(folder, args.cell, args.module.resolve())))
        return
    reports = {layout: fixture(folder, layout) for layout in LAYOUTS}
    if args.prepare_only:
        print(json.dumps(reports))
        return
    baseline = args.baseline.resolve()
    candidate = args.candidate.resolve()
    arms = [("baseline", baseline / TOOL), ("final", candidate / TOOL)]
    if args.prototype:
        arms.insert(1, ("prototype", args.prototype.resolve()))
    for layout in LAYOUTS:
        for arm, module in arms:
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(candidate if arm != "baseline" else baseline),
                    env.get("PYTHONPATH", ""),
                ]
            )
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(folder),
                "--cell",
                layout,
                "--module",
                str(module),
            ]
            result = json.loads(subprocess.check_output(cmd, env=env, text=True))
            if arm == "final" and result["max_candidates_per_group_per_batch"] > 1:
                raise ValueError("final exceeds a group's per-batch reservation")
            reports[layout][arm] = result
            print(layout, arm, result["group_candidates_by_batch"], flush=True)
        if len({reports[layout][arm]["queue_file_sha256"] for arm, _ in arms}) != 1:
            raise ValueError("queue files differ")
    receipt = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "batch_size": BATCH,
        "budget": BUDGET,
        "layouts": reports,
    }
    (folder / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--prototype", type=Path)
    parser.add_argument("--cell", choices=LAYOUTS)
    parser.add_argument("--module", type=Path)
    main(parser.parse_args())
