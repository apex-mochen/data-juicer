"""Check weighted mixture membership, order, payloads and Parquet readback via the CLI."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_sources(qqp_file, gsm_file):
    for name, records in (
        ("qqp", (r["question1"] + "\n" + r["question2"] for r in pq.read_table(
            qqp_file, columns=["question1", "question2"]
        ).to_pylist() if r["question1"] and r["question2"])),
        ("gsm", (r["question"] + "\n" + r["answer"] for r in (
            json.loads(line) for line in gsm_file.read_text(encoding="utf-8").splitlines()
        ))),
    ):
        yield name, [
            {"id": f"{name}-{i}", "text": text, "domain": name}
            for i, text in enumerate(records) if text.strip()
        ]


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    sources = list(read_sources(args.qqp, args.gsm))
    schema = pa.schema({"id": pa.string(), "text": pa.string(), "domain": pa.string()})
    for name, rows in sources:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), args.output / f"{name}.parquet")
    assert [len(rows) for _, rows in sources] == [40430, 7473], "Expected the QQP validation and GSM8K train splits"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(args.checkout.resolve()), env.get("PYTHONPATH")]))
    env["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
    common = [
        sys.executable, str(args.checkout.resolve() / "tools/postprocess/data_mixture.py"), "--data_path",
        "3", str((args.output / "qqp.parquet").resolve()), "1", str((args.output / "gsm.parquet").resolve()),
        "--num_proc", "1",
    ]
    report = {
        "commit": subprocess.check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {"qqp": digest(args.qqp), "gsm": digest(args.gsm)},
        "rows": {name: len(rows) for name, rows in sources},
        "versions": {"python": platform.python_version(), "datasets": datasets.__version__, "numpy": np.__version__,
                     "pyarrow": pa.__version__},
        "trials": [],
    }
    chosen = {}
    for tag, seed, budget, shuffle in [
        ("default", None, 8000, False), ("explicit-42", 42, 8000, False),
        ("seed-7", 7, 8000, False), ("seed-8", 8, 8000, False),
        ("seed-7-repeat", 7, 8000, False), ("seed-7-shuffled", 7, 8000, True),
        ("seed-8-oversampled", 8, 32768, True),
    ]:
        out = (args.output / f"{tag}.parquet").resolve()
        flags = [] if seed is None else ["--seed", str(seed)]
        if shuffle:
            flags.append("--shuffle")
        with (args.output / f"{tag}.log").open("wb") as log:
            subprocess.run([*common, "--max_samples", str(budget), "--export_path", str(out), *flags],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        table = pq.read_table(out)
        actual = table.to_pylist()
        effective_seed = seed if args.fixed and seed is not None else 42
        expected = []
        for (_, rows), n in zip(sources, [budget * 3 // 4, budget // 4]):
            perm = np.random.default_rng(effective_seed).permutation(len(rows))
            expected.extend(rows[i] for i in np.resize(perm, n))
        if shuffle:
            random.Random(seed).shuffle(expected)
        assert table.schema.equals(schema, check_metadata=False)
        assert actual == expected, tag
        ids = [row["id"] for row in actual]
        chosen[tag] = set(ids)
        report["trials"].append({
            "case": tag, "rows": len(ids), "unique_rows": len(set(ids)),
            "domains": dict(Counter(row["domain"] for row in actual)),
            "ordered_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "parquet_sha256": digest(out),
        })
    overlap = len(chosen["seed-7"] & chosen["seed-8"])
    assert chosen["default"] == chosen["explicit-42"]
    assert chosen["seed-7"] == chosen["seed-7-repeat"] == chosen["seed-7-shuffled"]
    assert (overlap < 8000) == args.fixed
    report["seed_7_vs_8"] = {"common": overlap, "different_per_8000_row_set": 8000 - overlap}
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["seed_7_vs_8"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qqp", type=Path, required=True, help="GLUE QQP validation parquet")
    parser.add_argument("--gsm", type=Path, required=True, help="GSM8K main train.jsonl")
    parser.add_argument("--checkout", type=Path, required=True, help="Data-Juicer checkout")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--fixed", action="store_true", help="Expect the CLI seed to control source selection")
    run(parser.parse_args())
