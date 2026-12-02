"""Extract an immutable CC-News sample and compute a simple repetition score."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REVISION = "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36"
COLUMNS = ["text", "title", "domain", "date", "url"]


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold())


def shingles(words):
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def score(text):
    words = tokenize(text)
    distinct_fraction = len(shingles(words)) / max(1, len(words) - 4)
    return distinct_fraction, len(words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--source-shard", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    fs = HfFileSystem(token=False)
    path = f"hf://datasets/vblagoje/cc_news@{REVISION}/plain_text/train-00000-of-00005.parquet"
    rows = []
    source = args.source_shard.open("rb") if args.source_shard else fs.open(path, "rb", block_size=4 << 20)
    with source as stream:
        reader = pq.ParquetFile(stream)
        for batch in reader.iter_batches(batch_size=4096, columns=COLUMNS):
            for row in batch.to_pylist():
                value, words = score(row["text"])
                if words < 64:
                    continue
                rows.append(dict(row, score=value, token_count=words))
                if len(rows) == args.rows:
                    break
            if len(rows) == args.rows:
                break
    if len(rows) != args.rows:
        raise ValueError(f"Expected {args.rows} usable rows")
    destination = args.output / "cc-news.parquet"
    pq.write_table(pa.Table.from_pylist(rows), destination, row_group_size=4096)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"revision": REVISION, "shard": path, "rows": len(rows), "sha256": digest}
    (args.output / "fixture.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
