"""Generate exact duplicates with signed and unsigned UIDs and an independent survivor oracle."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def make_fixture(output, name, uid_type, stops, groups, attachment):
    entries = []
    groups_per_span = [list(range(groups)), list(range(groups)), list(reversed(range(groups)))]
    random.Random(51943).shuffle(groups_per_span[1])
    positions = {}
    texts = [hashlib.sha512(f"uid-fixture:{group}".encode()).hexdigest() for group in range(groups)]
    for span in (2, 0, 1):
        start, stride = stops[span]
        for group in groups_per_span[span]:
            uid = start + group * stride
            row = {"id": f"{span}:{group}", "text": texts[group], "source_span": span}
            if attachment:
                row["attachment"] = attachment
            entries.append((uid, group, row))
            positions.setdefault(group, []).append(uid)

    assert len({uid for uid, _, _ in entries}) == len(entries)
    cross_partition = sum(len({uid // 1000 % 4 for uid in members}) > 1 for members in positions.values())
    assert cross_partition > 0
    table = pa.Table.from_pylist([row for _, _, row in entries])
    table = table.append_column("__dj__uid", pa.array([uid for uid, _, _ in entries], type=uid_type))
    pq.write_table(table, output / f"{name}.parquet", row_group_size=256)
    winners = {group: min(uids) for group, uids in positions.items()}
    oracle = [row for uid, group, row in entries if uid == winners[group]]
    assert len(oracle) == groups
    export = output / f"{name}.expected.jsonl"
    with export.open("w", encoding="utf-8", newline="\n") as handle:
        for row in oracle:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=handle)
    return {
        "input_rows": len(entries),
        "retained_rows": len(oracle),
        "cross_partition_duplicate_groups": cross_partition,
        "attachment_bytes_per_row": len(attachment),
        "uid_type": str(uid_type),
        "uid_min": min(uid for uid, _, _ in entries),
        "uid_max": max(uid for uid, _, _ in entries),
        "expected_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attachment-bytes", type=int, default=0)
    args = parser.parse_args()
    if args.attachment_bytes < 0:
        parser.error("--attachment-bytes must be nonnegative")
    args.output.mkdir(parents=True)
    groups = 4096
    signed = (1 << 63) - 1
    unsigned = (1 << 64) - 1
    cases = (
        ("signed", pa.int64(), ((-signed - 1, 1), (-1001, 13), (signed - groups + 1, 1))),
        ("unsigned", pa.uint64(), ((signed - groups // 2, 1), (signed + 10**8, 13), (unsigned - groups + 1, 1))),
    )
    attachment = "p" * args.attachment_bytes
    summary = {
        name: make_fixture(args.output, name, uid_type, stops, groups, attachment) for name, uid_type, stops in cases
    }
    (args.output / "fixture.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
