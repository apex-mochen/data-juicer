"""Measure signed review of real scored rows with in-file retry duplicates."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def prepare(source, path, tiles, rate):
    copies = [
        source.set_column(
            source.schema.get_field_index("id"),
            "id",
            pc.binary_join_element_wise(pa.scalar(str(i)), source["id"], ":"),
        )
        for i in range(tiles)
    ]
    rows = pa.concat_tables(copies)
    rng = random.Random(821)
    order = list(range(len(rows)))
    order.extend(rng.sample(order, int(len(rows) * rate)))
    rng.shuffle(order)
    shard = path.with_suffix(".parquet")
    pq.write_table(rows.take(pa.array(order, type=pa.int32())), shard, row_group_size=len(order))
    checksum = sha256(shard)
    path.write_text(
        json.dumps({"version": 1, "shards": [{"path": shard.name, "rows": len(order), "sha256": checksum}]}),
        encoding="utf-8",
    )
    return len(order), len(order) - len(rows), checksum


def main(args):
    args.output.mkdir(parents=True)
    entries = json.loads(args.source_manifest.read_bytes())["shards"]
    shards = [args.source_manifest.parent / entry["path"] for entry in entries]
    for shard, entry in zip(shards, entries, strict=True):
        if sha256(shard) != entry["sha256"] or pq.read_metadata(shard).num_rows != entry["rows"]:
            raise ValueError(f"source score shard does not match its receipt: {shard}")
    source = pq.read_table(shards)
    checkouts = {"before": args.before, "after": args.after}
    results = {
        "checkouts": {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for name, checkout in checkouts.items()
        },
        "source_shards": [entry["sha256"] for entry in entries],
        "source_rows": len(source),
        "python": sys.version.split()[0],
        "pyarrow": pa.__version__,
        "budget": 319,
        "cases": {},
    }
    inputs = {}
    for name, tiles, rate, batch_size in (
        ("default-batch", 1, 0.01, 2048),
        ("sparse-32k-batch", args.tiles, 0.01, 32768),
        ("sparse-full-batch", args.tiles, 0.01, None),
        ("dense-full-batch", args.tiles, 0.45, None),
    ):
        case = args.output / name
        case.mkdir()
        if (tiles, rate) not in inputs:
            manifest = case / "scores.json"
            inputs[tiles, rate] = (manifest, *prepare(source, manifest, tiles, rate))
        manifest, rows, retries, checksum = inputs[tiles, rate]
        batch = rows if batch_size is None else batch_size
        rounds = []
        expected = None
        for number in range(args.repeats):
            order = ("before", "after") if number % 2 == 0 else ("after", "before")
            measurements = {}
            for arm in order:
                checkout = checkouts[arm]
                output = case / f"{arm}-{number}.parquet"
                command = [
                    sys.executable,
                    "-m",
                    "tools.postprocess.contamination_review",
                    "--shard-manifest",
                    str(manifest),
                    "--threshold",
                    "0.3",
                    "--budget",
                    "319",
                    "--batch-size",
                    str(batch),
                    "--unique-id-key",
                    "id",
                    "--require-score-provenance",
                    "--payload-column",
                    "id",
                    "--payload-column",
                    "text",
                    "--output",
                    str(output),
                ]
                measurement = measure_cli(
                    command, checkout, os.environ | {"PYTHONPATH": str(checkout)}, output.with_suffix(".log")
                )
                result = pq.read_table(output)
                if expected is None:
                    expected = result
                assert len(result) == 319 and len(set(result["id"].to_pylist())) == 319
                assert result.equals(expected, check_metadata=True)
                measurements[arm] = measurement
            rounds.append({"order": order, **measurements})
        results["cases"][name] = {
            "input_rows": rows,
            "injected_retries": retries,
            "sha256": checksum,
            "batch_size": batch,
            "ordered_queue_equal": True,
            "rounds": rounds,
            "median_seconds": {arm: median(run[arm]["seconds"] for run in rounds) for arm in checkouts},
        }
        print(name, results["cases"][name]["median_seconds"], flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "source-manifest", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--tiles", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    main(parser.parse_args())
