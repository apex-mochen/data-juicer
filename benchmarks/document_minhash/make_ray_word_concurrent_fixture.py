"""Build four long-document groups and an independent exact-copy oracle."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_word_token_streaming import corpus_text


def make_fixture(source, output):
    output.mkdir(parents=True)
    segment_chars = 1 << 20
    text = corpus_text(source, 4 * segment_chars)
    segments = [text[start : start + segment_chars] for start in range(0, len(text), segment_chars)]
    for tokenization in ("space", "punctuation"):
        texts = [
            (
                ((part + " ") * 4)[: 4 * segment_chars]
                if tokenization == "space"
                else ((part.replace(" ", "，") + "，") * 4)[: 4 * segment_chars]
            )
            for part in segments
        ]
        assert len(texts) == 4 and all(len(value) == 4 * segment_chars for value in texts)
        originals = [
            {"id": f"{tokenization}-{index}", "domain": "multilingual", "text": value}
            for index, value in enumerate(texts)
        ]
        copies = [{**originals[index], "id": f"{tokenization}-{index}-copy"} for index in (1, 3)]
        table = pa.Table.from_pylist(originals + copies)
        pq.write_table(table, output / f"{tokenization}.parquet", row_group_size=1)
        with (output / f"{tokenization}.expected.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in originals:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)


def mix_with_background(source, long_input, output):
    long_rows = pq.read_table(long_input)
    background = pq.read_table(source, columns=long_rows.column_names)
    ids = set(background["id"].to_pylist())
    if ids.intersection(long_rows["id"].to_pylist()):
        raise ValueError("Long document IDs overlap with the background input")
    parts = []
    start = 0
    for index in range(len(long_rows)):
        stop = index * len(background) // len(long_rows)
        parts.extend((background.slice(start, stop - start), long_rows.slice(index, 1)))
        start = stop
    parts.append(background.slice(start))
    pq.write_table(pa.concat_tables(parts), output, row_group_size=256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--with-background", action="store_true", help="also interleave the long rows in the source")
    args = parser.parse_args()
    make_fixture(args.source, args.output)
    if args.with_background:
        for mode in ("space", "punctuation"):
            mix_with_background(args.source, args.output / f"{mode}.parquet", args.output / f"{mode}-mixed.parquet")
