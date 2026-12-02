"""Check a heavy-tailed MinHash workload through the real CLI and a fresh-process cache probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import subprocess
import sys

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def probe(fixture):
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import _has_cross_batch_repeats

    with pa.memory_map(str(fixture), "r") as stream:
        column = pa.ipc.open_file(stream).read_all().column("text")
        process = psutil.Process()
        before = process.memory_info()
        decision = _has_cross_batch_repeats(column, 128, 1)
        after = process.memory_info()
        if not hasattr(after, "peak_wset"):
            raise RuntimeError("The peak working-set measurement requires Windows.")
        return {"enable_cache": decision, "driver_peak_wset_increment_bytes": after.peak_wset - before.peak_wset}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--public-input", type=Path)
    parser.add_argument("--helpers", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe)))
        return
    sys.path.insert(0, str(args.helpers.resolve()))
    from benchmark_multilingual import run

    root = args.output.resolve()
    root.mkdir()
    rows = 16384
    slot = min(random.Random(0).sample(range(rows), 4096))
    results = {"rows": rows, "outlier_ordinal": slot, "outlier_payload_bytes": 32 << 20, "layouts": {}}
    extra = [Path(x) for x in os.getenv("PYTHONPATH", "").split(os.pathsep) if x]
    public_texts = None
    if args.public_input:
        with args.public_input.open("rb") as stream:
            results["public_input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        original = pq.read_table(args.public_input, columns=["text"]).column("text")
        public_texts = original.take([i * len(original) // rows for i in range(rows)]).to_pylist()
    for layout in ("long", "short"):
        folder = root / layout
        folder.mkdir()
        texts = [f"sample number {i % 1024} records contain code {i % 1024}" for i in range(rows)]
        if public_texts is not None:
            texts = list(public_texts)
        if layout == "long":
            texts[slot] = "prefix " + "a" * (32 << 20) + " suffix"
        table = pa.table({"id": range(rows), "text": texts})
        ipc, parquet = folder / "input.arrow", folder / "input.parquet"
        with pa.OSFile(str(ipc), "wb") as out, pa.ipc.new_file(out, table.schema) as writer:
            writer.write_table(table)
        pq.write_table(table, parquet)
        del texts, table
        records = results["layouts"][layout] = []
        expected = None
        for pair in range(3):
            arms = [("before", args.baseline), ("after", args.candidate)]
            for arm, checkout in arms if pair % 2 == 0 else reversed(arms):
                checkout = checkout.resolve()
                env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [checkout, *extra])))
                output = subprocess.check_output(
                    [sys.executable, __file__, "--probe", str(ipc)], cwd=checkout, env=env
                )
                diagnostic = json.loads(output.decode().splitlines()[-1])
                result = run(
                    checkout,
                    parquet,
                    folder / f"{arm}-{pair}",
                    1,
                    rows,
                    extra,
                    operator_args={
                        "window_size": 3,
                        "tokenization": "space",
                        "lowercase": False,
                        "num_permutations": 32,
                        "num_bands": 8,
                        "num_rows_per_band": 4,
                    },
                    trace_num=319,
                )
                parity = [result["retained"], result["trace"], diagnostic["enable_cache"]]
                if expected is None:
                    expected = parity
                assert parity == expected, (layout, pair, arm, parity, expected)
                records.append({"arm": arm, "pair": pair, **diagnostic, **result})
                (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
                print(layout, pair, arm, result["seconds"], diagnostic, flush=True)


if __name__ == "__main__":
    main()
