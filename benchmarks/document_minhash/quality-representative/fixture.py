"""Prepare a controlled near-duplicate fixture from a pinned FineWeb-Edu sample."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

FOOTER = "\nRelated content Subscribe to our newsletter Share this article Privacy policy Contact us"
BASE_SHA256 = "dc089b36c3918a7e698736e401d50668f3f3b9bac9437c20c92f58dd5ca2bd83"


def shingles(text):
    tokens = text.lower().split()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with args.source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == BASE_SHA256
    source = pq.read_table(args.source).to_pylist()
    rows, similarities = [], []
    for idx, record in enumerate(source[:2048]):
        original = dict(record, base_number=idx, injected=False, selection_score=record["score"])
        if idx % 2 == 0 and len(shingles(record["text"])) >= 180:
            altered = dict(
                original,
                text=record["text"] + FOOTER,
                injected=True,
                selection_score=record["score"] - 1,
            )
            left, right = shingles(original["text"]), shingles(altered["text"])
            similarities.append(len(left & right) / len(left | right))
            rows.append(altered)
        rows.append(original)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "training.parquet")
    pq.write_table(pa.Table.from_pylist(source[2048:]), args.output / "holdout.parquet")
    receipt = {
        "source_sha256": BASE_SHA256,
        "originals": 2048,
        "holdout_rows": len(source[2048:]),
        "injected_rows": len(similarities),
        "five_word_jaccard_min": min(similarities),
        "five_word_jaccard_median": median(similarities),
    }
    (args.output / "fixture.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
