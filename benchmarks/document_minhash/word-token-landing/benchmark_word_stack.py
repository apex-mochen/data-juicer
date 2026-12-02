"""Compare the staged standalone MinHash CPU patches on public long-document mixtures."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import datasets
import numpy
import pyarrow as pa
import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(corpus, path, long_bytes):
    table = pq.read_table(corpus, columns=["domain", "text"])
    source = table.to_pylist()
    rows = [{"id": index, "text": row["text"]} for index, row in enumerate(source[:4096])]
    if long_bytes:
        # Keep source types separate when joining short public records into long documents.
        groups = [
            [row["text"].replace(chr(10), " ") for row in source if row["domain"] == domain]
            for domain in sorted(set(table["domain"].to_pylist()))
        ]
        for group_no, group in enumerate(groups):
            for variant in range(2):
                start = variant * (len(group) // 2)
                pieces = group[start:] + group[:start]
                while True:
                    payload = (" ".join(pieces)).encode("utf-8")
                    if len(payload) >= long_bytes:
                        break
                    pieces += pieces
                text = f"source {group_no} variant {variant} " + payload[:long_bytes].decode("utf-8", errors="ignore")
                for _ in range(2):
                    rows.append({"id": len(rows), "text": text})
    pq.write_table(pa.Table.from_pylist(rows), path)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "main", "batch", "stream", "combined", "helpers", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.helpers.resolve()))
    from benchmark_multilingual import run

    output = args.output.resolve()
    output.mkdir()
    arms = ("main", "batch", "stream", "combined")
    report = {
        "revisions": {
            arm: subprocess.check_output(["git", "-C", str(getattr(args, arm)), "rev-parse", "HEAD"], text=True).strip()
            for arm in arms
        },
        "source_sha256": digest(args.corpus),
        "platform": platform.system(),
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "numpy": numpy.__version__,
        "pyarrow": pa.__version__,
        "workloads": {},
    }
    for size, rounds in ((4 << 20, 3), (1 << 20, 2), (0, 2)):
        folder = output / str(size)
        folder.mkdir()
        corpus = folder / "input.parquet"
        rows = build(args.corpus, corpus, size)
        runs = []
        report["workloads"][str(size)] = {"rows": rows, "input_parquet_sha256": digest(corpus), "runs": runs}
        expected = None
        for index in range(rounds):
            order = arms[index:] + arms[:index]
            for arm in order:
                result = run(
                    getattr(args, arm).resolve(),
                    corpus,
                    folder / f"{arm}-{index}",
                    1,
                    rows,
                    [],
                    operator_args={
                        "window_size": 4,
                        "tokenization": "space",
                        "lowercase": True,
                        "num_permutations": 128,
                        "num_bands": 16,
                        "num_rows_per_band": 8,
                    },
                    trace_num=319,
                )
                output_digests = (result["retained"], result["trace"])
                if expected is None:
                    expected = output_digests
                if output_digests != expected:
                    raise ValueError(f"Different retained rows or trace bytes for {size} {index} {arm}")
                runs.append({"arm": arm, "round": index, **result})
                (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(size, index, arm, f"{result['seconds']:.3f} s", flush=True)


if __name__ == "__main__":
    main()
