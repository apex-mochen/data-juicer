"""Compare two Data-Juicer review CLIs on source and simulated quota layouts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_layouts(ref, source, work, baseline):
    folders = {name: work / name for name in ("source", "partitioned", "interleaved")}
    for directory in folders.values():
        directory.mkdir(parents=True, exist_ok=True)
    table, _, _ = ref.prepare(source, folders["source"], baseline)
    if table.num_rows != 35189 or len(set(table["id"].to_pylist())) != len(table):
        raise ValueError("Unexpected source identity set")
    by_bucket = defaultdict(list)
    labels = []
    for i, identity in enumerate(table["id"].to_pylist()):
        code = (
            int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
            % 96
        )
        label = f"bucket-{code:02}"
        labels.append(label)
        by_bucket[label].append(i)
    table = table.append_column("review_group", pa.array(labels))
    pos = 0
    for shard in range(4):
        filename = f"part-{shard:02}.parquet"
        size = pq.read_metadata(folders["source"] / filename).num_rows
        pq.write_table(
            table.slice(pos, size),
            folders["interleaved"] / filename,
            row_group_size=1024,
            compression="zstd",
        )
        pos += size
        with pq.ParquetWriter(
            folders["partitioned"] / filename, table.schema, compression="zstd"
        ) as writer:
            for code in range(24 * shard, 24 * (shard + 1)):
                writer.write_table(table.take(by_bucket[f"bucket-{code:02}"]))
    for name in ("partitioned", "interleaved"):
        directory = folders[name]
        files = sorted(directory.glob("part-*.parquet"))
        ref.call_cli(
            baseline,
            ["--shards", *files, "--write-shard-manifest", directory / "manifest.json"],
        )
    return folders


def reference(ref, oracle, folder, group_key, groups):
    files = sorted(folder.glob("part-*.parquet"))
    rows = pa.concat_tables([pq.read_table(path) for path in files])
    if len(set(rows["id"].to_pylist())) != 35189:
        raise AssertionError("Missing or duplicated identity")
    original = (
        rows.drop_columns(["review_group"])
        if "review_group" in rows.column_names
        else rows
    )
    ordered = original.sort_by("id").to_pylist()
    payload_sha = digest(
        json.dumps(
            ordered, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )
    details = oracle.explanations(
        files,
        budget=ref.BUDGET,
        threshold=0.3,
        suites=dict.fromkeys(ref.NAMES, 48),
        groups=groups,
        group_key=group_key,
        unique_id="id",
    )
    expected = rows.take([entry["representative"]["ordinal"] for entry in details])
    reasons = [
        [
            dict(
                kind=r["kind"],
                name=r["name"],
                shard=r["shard"],
                row_group=r["row_group"],
                row=r["row_in_group"],
            )
            for r in entry["reasons"]
        ]
        for entry in details
    ]
    presence, sizes = [], []
    eligible_rows = 0
    for path in files:
        with pq.ParquetFile(path) as reader:
            for rg in range(reader.num_row_groups):
                chunk = reader.read_row_group(rg, columns=[group_key, ref.STATS])
                labels = [
                    r[group_key]
                    for r in chunk.to_pylist()
                    if r[ref.STATS]["contamination_ratio"] > 0.3
                ]
                eligible_rows += len(labels)
                presence.append(len(set(labels).intersection(groups)))
                sizes.append(len(chunk))
    reason_counts = Counter(r["kind"] for entry in reasons for r in entry)
    assert len(expected) == 319 and eligible_rows == 26488 and max(sizes) <= 2048
    facts = dict(
        rows=len(rows),
        eligible_rows=eligible_rows,
        budget=len(expected),
        by_id_payload_sha256=payload_sha,
        groups_configured=len(groups),
        batches=len(sizes),
        batch_rows_min_median_max=[min(sizes), median(sizes), max(sizes)],
        eligible_groups_per_batch_histogram=dict(sorted(Counter(presence).items())),
        reason_counts=dict(reason_counts),
        ordered_ids_sha256=digest(
            ("\n".join(expected["id"].to_pylist()) + "\n").encode()
        ),
        ordered_reasons_sha256=digest(
            json.dumps(reasons, sort_keys=True, separators=(",", ":")).encode()
        ),
        manifest=json.loads((folder / "manifest.json").read_text(encoding="utf-8")),
    )
    return expected, reasons, facts


def switches(ref, manifest, key, groups):
    opts = [
        "--shard-manifest",
        manifest,
        "--budget",
        ref.BUDGET,
        "--threshold",
        0.3,
        "--unique-id-key",
        "id",
        "--require-score-provenance",
        "--group-key",
        key,
        "--explain-selection",
        "--batch-size",
        2048,
    ]
    for name in ref.NAMES:
        opts.extend(["--reserve-suite", name, 48])
    for name, seats in groups.items():
        opts.extend(["--reserve-group", name, seats])
    return opts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "candidate", "work"):
        ap.add_argument(name, type=Path)
    ap.add_argument(
        "--reference-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "review-reservations",
    )
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument(
        "--workloads",
        choices=("source", "partitioned", "interleaved"),
        nargs="+",
        default=("source", "partitioned", "interleaved"),
    )
    args = ap.parse_args()
    if args.pairs < 2:
        ap.error("use at least two measured pairs to alternate invocation order")
    sys.path[:0] = [str(args.reference_dir.resolve()), str(args.baseline.resolve())]
    ref = load("prior_replay", args.reference_dir / "benchmark.py")
    oracle = load("quota_oracle", args.reference_dir / "reason_oracle.py")
    checkouts = {
        "baseline": args.baseline.resolve(),
        "candidate": args.candidate.resolve(),
    }

    def fingerprints():
        return {
            name: digest((checkout / ref.CLI).read_text(encoding="utf-8").encode())
            for name, checkout in checkouts.items()
        }

    stamps = fingerprints()
    assert len(set(stamps.values())) == 2, "Compare distinct CLI implementations"
    folders = make_layouts(ref, args.source, args.work.resolve(), checkouts["baseline"])
    prepared = {}
    results = dict(
        python=platform.python_version(),
        pyarrow=pa.__version__,
        os=platform.system(),
        batch_size=2048,
        measured_pairs=args.pairs,
        warmup_pairs=1,
        original_shards_sha256=ref.INPUT_HASHES,
        cli_sha256_lf=stamps,
        workloads={},
    )
    for name in args.workloads:
        directory = folders[name]
        groups = (
            dict.fromkeys(ref.NAMES, 24)
            if name == "source"
            else dict.fromkeys(
                [*(f"bucket-{i:02}" for i in range(96)), "unseen-source"], 1
            )
        )
        key = "source" if name == "source" else "review_group"
        expected, reasons, facts = reference(ref, oracle, directory, key, groups)
        prepared[name] = (
            expected,
            reasons,
            switches(ref, directory / "manifest.json", key, groups),
        )
        results["workloads"][name] = dict(**facts, runs=[])
        print(name, facts["eligible_groups_per_batch_histogram"], flush=True)
    if len({w["by_id_payload_sha256"] for w in results["workloads"].values()}) != 1:
        raise ValueError("Source scores or payloads changed during layout construction")
    names = list(prepared)
    for pair in range(args.pairs + 1):
        pivot = pair % len(names)
        for name in names[pivot:] + names[:pivot]:
            modes = list(checkouts)
            if pair % 2 == 0:
                modes.reverse()
            expected, reasons, opts = prepared[name]
            stats = results["workloads"][name]
            for mode in modes:
                path = folders[name] / f"queue-{pair}-{mode}.parquet"
                elapsed = ref.call_cli(checkouts[mode], [*opts, "--output", path])
                ref.validate(path, "on", expected, reasons)
                sha = digest(path.read_bytes())
                if sha != stats.setdefault("output_parquet_sha256", sha):
                    raise AssertionError("Nonidentical serialized queues")
                stats["output_bytes"] = path.stat().st_size
                if pair:
                    stats["runs"].append(
                        dict(
                            pair=pair,
                            mode=mode,
                            seconds=elapsed,
                            input_rows_per_second=stats["rows"] / elapsed,
                        )
                    )
        print("Completed round", pair, flush=True)
    assert stamps == fingerprints(), "CLI files changed during the comparison"
    for stats in results["workloads"].values():
        medians = {}
        for mode in checkouts:
            seconds = [r["seconds"] for r in stats["runs"] if r["mode"] == mode]
            medians[mode] = median(seconds)
            stats[mode] = dict(
                seconds_min_median_max=[min(seconds), median(seconds), max(seconds)],
                rows_per_second_at_median_time=stats["rows"] / median(seconds),
            )
        stats["median_throughput_ratio"] = medians["baseline"] / medians["candidate"]
        stats["validated_exports"] = 2 * (args.pairs + 1)
        print(stats["median_throughput_ratio"], flush=True)
    (args.work / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
