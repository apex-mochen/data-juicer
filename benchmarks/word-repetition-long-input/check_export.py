"""Compare every field of the completed Parquet outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def check(directory):
    results = json.loads((directory / "results.json").read_bytes())
    exports = {}
    for name, record in results.items():
        baseline = pq.read_table(directory / f"{name}-main-0" / "out.parquet")
        source = pq.read_table(directory / f"{name}.parquet").to_pylist()
        rows = baseline.to_pylist()
        assert all(row["text"] == source[row["row_id"]]["text"] for row in rows)
        for arm in ("main", "candidate"):
            for index in range(len(record[arm])):
                output = pq.read_table(directory / f"{name}-{arm}-{index}" / "out.parquet")
                if not output.equals(baseline):
                    raise ValueError(f"Parquet content differs for {name}/{arm}/{index}")
        encoded = json.dumps(rows, sort_keys=True, ensure_ascii=True).encode()
        exports[name] = {"rows": len(rows), "sha256": hashlib.sha256(encoded).hexdigest()}
    return exports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2))
