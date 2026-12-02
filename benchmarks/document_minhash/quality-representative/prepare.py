"""Extract bounded chunks from pinned public FineWeb-Edu Parquet files."""

import argparse
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
COLUMNS = ["id", "text", "url", "dump", "score", "token_count"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=4096, help="rows per shard")
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    filesystem = HfFileSystem(token=False)
    args.output.mkdir(parents=True, exist_ok=False)
    for i in range(args.shards):
        path = f"hf://datasets/HuggingFaceFW/fineweb-edu@{REVISION}/sample/10BT/{i:03}_00000.parquet"
        with filesystem.open(path, "rb", block_size=8 << 20) as source:
            parquet = pq.ParquetFile(source)
            batches = parquet.iter_batches(batch_size=args.rows, columns=COLUMNS)
            table = pa.Table.from_batches([next(batches)])
        out = args.output / f"{i:03}.parquet"
        pq.write_table(table, out)
        with out.open("rb") as stream:
            print(out.name, len(table), hashlib.file_digest(stream, "sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    main()
