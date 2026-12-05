"""Prepare the immutable CC-News prefix and official word lists for this replay."""

import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem


REVISION = "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36"
SHARD = f"hf://datasets/vblagoje/cc_news@{REVISION}/plain_text/train-00000-of-00005.parquet"
MIN_WORDS = 64
NUM_ROWS = 8192
ASSET_SHA256 = {
    "stopwords.json": "0867365c99ad8350f27cfd867c418d992c71df080bbe8eee8a99792e4fa11e88",
    "flagged_words.json": "b9ce869ad4d9e92e979ce1dda36143452bb7c1733106bdab36ec08248f8d82df",
}


def main(args):
    args.output.mkdir()
    selected = []
    raw = args.shard.open("rb") if args.shard else HfFileSystem(token=False).open(SHARD, "rb", block_size=4 << 20)
    with raw:
        batches = pq.ParquetFile(raw).iter_batches(batch_size=4096, columns=["text"])
        for batch in batches:
            selected.extend(
                text for text in batch.column(0).to_pylist()
                if len(re.findall(r"[^\W_]+", text.casefold())) >= MIN_WORDS
            )
            if len(selected) >= NUM_ROWS:
                break
    if len(selected) < NUM_ROWS:
        raise ValueError(f"Expected {NUM_ROWS} eligible CC-News rows")
    pq.write_table(pa.table({"text": selected[:NUM_ROWS]}), args.output / "cc-news.parquet")
    assets = args.output / "assets"
    assets.mkdir()
    for name, expected in ASSET_SHA256.items():
        url = f"https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/data_juicer/{name}"
        with urlopen(url, timeout=30) as response:
            body = response.read()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        (assets / name).write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=Path)
    main(parser.parse_args())
