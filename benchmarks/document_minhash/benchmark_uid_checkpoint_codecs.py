"""Compare temporary UID checkpoint codecs before running Ray end-to-end pairs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def run(table, path, options):
    started = perf_counter()
    pq.write_table(table, path, row_group_size=1024, **options)
    written = perf_counter()
    projected = pq.read_table(path, columns=["text", "__dj__uid"])
    projected_read = perf_counter()
    full = pq.read_table(path)
    full_read = perf_counter()
    assert projected.equals(table.select(["text", "__dj__uid"]))
    assert full.equals(table)
    footer = pq.ParquetFile(path).metadata
    codecs = sorted(
        {
            footer.row_group(i).column(j).compression
            for i in range(footer.num_row_groups)
            for j in range(footer.num_columns)
        }
    )
    return {
        "bytes": path.stat().st_size,
        "row_groups": footer.num_row_groups,
        "codecs": codecs,
        "write_seconds": written - started,
        "projected_read_seconds": projected_read - written,
        "full_read_seconds": full_read - projected_read,
        "combined_seconds": full_read - started,
    }


def measure(name, input_path, output, repeats):
    source = pq.read_table(input_path)
    table = source.append_column("__dj__uid", pa.array(np.arange(source.num_rows, dtype=np.int64)))
    variants = {
        "snappy": {},
        "lz4": {"compression": "lz4"},
        "zstd1": {"compression": "zstd", "compression_level": 1},
        "none": {"compression": "NONE"},
    }
    results = {codec: [] for codec in variants}
    order = list(variants)
    for number in range(repeats):
        offset = number % len(order)
        for codec in order[offset:] + order[:offset]:
            path = output / f"{name}-{number}-{codec}.parquet"
            sample = run(table, path, variants[codec])
            results[codec].append(sample)
            path.unlink()
    stats = {}
    for codec, samples in results.items():
        stats[codec] = {k: median(sample[k] for sample in samples) for k in samples[0] if k != "codecs"}
    print(json.dumps({"scenario": name, "rows": source.num_rows, "medians": stats}), flush=True)
    return {"input_rows": source.num_rows, "runs": results, "medians": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("wide", "mixed", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report = {
        "ray_used": False,
        "row_group_size": 1024,
        "scenarios": {
            scenario: measure(scenario, getattr(args, scenario), args.output, args.repeats)
            for scenario in ("wide", "mixed")
        },
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
