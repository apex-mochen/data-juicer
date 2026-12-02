"""Replay the optional selection reasons with a full-sort oracle on the three-suite corpus."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq


INPUT_HASHES = (
    "8ee141cababac0617d00a6cae7f703b4184bd43a56ee3d96b61ae4fe0404ae08",
    "03393ee56ce0ed602b3d8746ac7fc838129ea5dc519db7dcfd1ffba0797a08a4",
    "ac5331660cece3a37807f1467d7085c5e129fe422c1c7377d2c4125caefb8940",
    "5e44fd3cda691af0c380724dbb232d226cfcf4498b284a7f496cdbbd1508ee57",
)
NAMES = ("gsm8k", "paws-x-zh", "qqp")
STATS = "__dj__stats__"
REASONS = "selection_reasons"
CLI = "tools/postprocess/contamination_review.py"
BUDGET = 319


def digest(data):
    return hashlib.sha256(data).hexdigest()


def call_cli(checkout, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(checkout), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = perf_counter()
    result = subprocess.run(
        [sys.executable, checkout / CLI, *map(str, args)], env=env, capture_output=True
    )
    elapsed = perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return elapsed


def prepare(source, work, checkout):
    files, tables, positions = [], [], []
    for shard, sha in enumerate(INPUT_HASHES):
        original = source / "jobs" / f"score-{shard:02}" / "scored.parquet"
        if digest(original.read_bytes()) != sha:
            raise ValueError(f"Unexpected source shard {shard}")
        data = pq.read_table(original)
        source_labels = [row_id.rsplit(":", 1)[0] for row_id in data["id"].to_pylist()]
        data = data.append_column("source", pa.array(source_labels))
        path = work / f"part-{shard:02}.parquet"
        pq.write_table(data, path, row_group_size=1024, compression="zstd")
        files.append(path)
        tables.append(data)
        # Derive physical positions from the actual written Parquet footer.
        metadata = pq.read_metadata(path)
        for row_group in range(metadata.num_row_groups):
            positions.extend(
                (shard, row_group, row)
                for row in range(metadata.row_group(row_group).num_rows)
            )
    table = pa.concat_tables(tables)
    manifest = work / "manifest.json"
    call_cli(checkout, ["--shards", *files, "--write-shard-manifest", manifest])
    return table, positions, manifest


def oracle(table, positions):
    rows = table.to_pylist()
    ids = table["id"].to_pylist()
    if len(set(ids)) != len(ids) or len(ids) != 35189:
        raise ValueError("This public input requires 35,189 distinct stable IDs")
    eligible = [
        i for i, row in enumerate(rows) if row[STATS]["contamination_ratio"] > 0.3
    ]

    def overall(i):
        score = rows[i][STATS]
        return -score["contamination_ratio"], -score["contamination_ngram_count"], i

    ranking = sorted(eligible, key=overall)
    reasons = defaultdict(list)

    def mark(i, kind, name):
        shard, group, row = positions[i]
        reasons[i].append(
            {"kind": kind, "name": name, "shard": shard, "row_group": group, "row": row}
        )

    for name in NAMES:
        suite = {
            i: rows[i][STATS]["contamination_breakdown"]["suites"][name]
            for i in eligible
        }
        candidates = [i for i in eligible if suite[i]["ratio"] > 0.3]
        for i in sorted(
            candidates, key=lambda i: (-suite[i]["ratio"], -suite[i]["ngram_count"], i)
        )[:48]:
            mark(i, "suite", name)
    for name in NAMES:
        for i in [i for i in ranking if rows[i]["source"] == name][:24]:
            mark(i, "group", name)
    reserve_count = len(reasons)
    for i in ranking:
        if len(reasons) == BUDGET:
            break
        if i not in reasons:
            mark(i, "global", None)
    selected = sorted(reasons, key=overall)
    selected_reasons = [reasons[i] for i in selected]
    counts = Counter(reason["kind"] for entry in selected_reasons for reason in entry)
    return (
        table.take(selected),
        selected_reasons,
        {
            "rows": len(rows),
            "distinct_ids": len(set(ids)),
            "eligible": len(eligible),
            "input_source_counts": dict(Counter(row["source"] for row in rows)),
            "eligible_source_counts": dict(
                Counter(rows[i]["source"] for i in eligible)
            ),
            "rows_with_a_reservation": reserve_count,
            "rows_with_suite_and_group": sum(
                {r["kind"] for r in entry} == {"suite", "group"}
                for entry in selected_reasons
            ),
            "reason_counts": dict(counts),
            "reason_records": sum(counts.values()),
            "ordered_ids_sha256": digest(
                ("\n".join(ids[i] for i in selected) + "\n").encode()
            ),
            "ordered_reasons_sha256": digest(
                json.dumps(
                    selected_reasons, sort_keys=True, separators=(",", ":")
                ).encode()
            ),
        },
    )


def validate(path, mode, expected, reasons):
    table = pq.read_table(path)
    if mode == "on":
        if table.schema.names[-1] != REASONS or table[REASONS].to_pylist() != reasons:
            raise ValueError(
                "Reason, name, manifest shard, row group, or source row offset disagrees with the oracle"
            )
        table = table.drop_columns([REASONS])
    if not table.equals(expected) or not table.schema.equals(
        expected.schema, check_metadata=True
    ):
        raise ValueError(
            "The selected payload, schema, metadata or order disagrees with the oracle"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Three-suite scoring session containing jobs/score-*/scored.parquet",
    )
    parser.add_argument(
        "checkout", type=Path, help="Data-Juicer source containing --explain-selection"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Data-Juicer source before explanations",
    )
    parser.add_argument("work", type=Path)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are required to alternate order")
    checkout = args.checkout.resolve()
    baseline = args.baseline.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    fingerprint = digest((checkout / CLI).read_text(encoding="utf-8").encode())
    table, positions, manifest = prepare(args.source, args.work, checkout)
    expected, reasons, summary = oracle(table, positions)
    opts = [
        "--shard-manifest",
        manifest,
        "--budget",
        BUDGET,
        "--threshold",
        0.3,
        "--unique-id-key",
        "id",
        "--require-score-provenance",
        "--group-key",
        "source",
    ]
    for name in NAMES:
        opts.extend(["--reserve-suite", name, 48, "--reserve-group", name, 24])
    runs = []
    # Every measured invocation starts a fresh interpreter and verifies the same manifest.
    cycles = [
        ("before", "off", "on"),
        ("off", "on", "before"),
        ("on", "before", "off"),
        ("on", "off", "before"),
        ("off", "before", "on"),
        ("before", "on", "off"),
    ]
    for pair in range(args.pairs + 1):
        order = cycles[(pair - 1) % len(cycles)]
        for mode in order:
            path = args.work / f"pair-{pair}-{mode}.parquet"
            switches = ["--explain-selection"] if mode == "on" else []
            seconds = call_cli(
                baseline if mode == "before" else checkout,
                [*opts, *switches, "--output", path],
            )
            validate(path, mode, expected, reasons)
            if pair:
                runs.append(
                    {
                        "pair": pair,
                        "mode": mode,
                        "seconds": seconds,
                        "input_rows_per_second": len(table) / seconds,
                        "bytes": path.stat().st_size,
                        "output_sha256": digest(path.read_bytes()),
                    }
                )
    if digest((checkout / CLI).read_text(encoding="utf-8").encode()) != fingerprint:
        raise RuntimeError("CLI source changed while running")
    summary.update(
        {
            "review_cli_sha256_lf": fingerprint,
            "baseline_review_cli_sha256_lf": digest(
                (baseline / CLI).read_text(encoding="utf-8").encode()
            ),
            "inputs_sha256": list(INPUT_HASHES),
            "derived_manifest": json.loads(manifest.read_text(encoding="utf-8")),
            "python": sys.version.split()[0],
            "pyarrow": pa.__version__,
            "rounds": args.pairs,
            "verified_exports": 3 * (args.pairs + 1),
            "runs": runs,
            "median_input_rows_per_second": {
                m: median(r["input_rows_per_second"] for r in runs if r["mode"] == m)
                for m in ("before", "off", "on")
            },
            "median_seconds": {
                m: median(r["seconds"] for r in runs if r["mode"] == m)
                for m in ("before", "off", "on")
            },
        }
    )
    (args.work / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("eligible", "reason_counts", "median_input_rows_per_second")
            }
        )
    )


if __name__ == "__main__":
    main()
