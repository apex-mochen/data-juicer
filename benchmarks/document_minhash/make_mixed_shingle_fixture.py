"""Extend the wide Ray fixture with texts on both sides of the shingle cutoff."""

import argparse
import base64
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def seeded_bytes(label, length):
    return hashlib.shake_256(label.encode("ascii")).digest(length)


def generated_text(label, characters, use_unicode):
    data = seeded_bytes(label, characters)
    if use_unicode:
        return "".join(chr(0x4E00 + value) for value in data)
    alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789"
    translation = bytes(alphabet[value % len(alphabet)] for value in range(256))
    return data.translate(translation).decode("ascii")


def first_text_rows(rows):
    seen = set()
    for row in rows:
        if row["text"] not in seen:
            seen.add(row["text"])
            yield row


def make_rows(specs):
    appended = []
    for group, count, characters in specs:
        for index in range(count):
            label = f"{group}-{index:03d}"
            text = generated_text(label, characters, use_unicode=index % 2 == 1)
            appended.append(
                {
                    "id": f"ray-minhash-mixed-{label}",
                    "domain": "seeded-mixed-fixture",
                    "text": text,
                    "attachment": base64.b64encode(seeded_bytes(f"attachment-{label}", 24 * 1024)).decode("ascii"),
                }
            )
    duplicated = appended[-2] | {
        "id": "ray-minhash-mixed-very-long-exact-copy",
        "attachment": base64.b64encode(seeded_bytes("mixed-copy-attachment", 24 * 1024)).decode("ascii"),
    }
    appended.append(duplicated)
    random.Random(41).shuffle(appended)
    return appended


def main(args):
    source = pq.read_table(args.input)
    original = source.to_pylist()
    expected = [json.loads(line) for line in args.expected_export.read_text(encoding="utf-8").splitlines()]
    if list(first_text_rows(original)) != expected or len(original) != 1159 or len(expected) != 1101:
        raise ValueError("Use the 1,159-row wide fixture and its independent 1,101-row export")
    specs = [
        ("short", 128, 192),
        ("one-group-boundary", 32, 131081),
        ("first-streamed-window", 32, 131082),
        ("medium-streamed", 8, 262144),
        ("very-long", 2, 2097152),
    ]
    appended = make_rows(specs)
    mixed = original.copy()
    for index, row in reversed(list(enumerate(appended))):
        mixed.insert(index * len(original) // len(appended), row)
    expected_rows = list(first_text_rows(mixed))
    assert len(mixed) == 1362 and len(expected_rows) == 1303

    args.output.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(mixed, schema=source.schema),
        args.output / "mixed-with-attachments.parquet",
        row_group_size=256,
    )
    with (args.output / "mixed-expected.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in expected_rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=handle)
    summary = {
        "input_rows": len(mixed),
        "expected_rows": len(expected_rows),
        "original_rows": len(original),
        "injected_text_lengths": {
            str(length): count for length, count in sorted(Counter(len(row["text"]) for row in appended).items())
        },
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
