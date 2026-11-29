"""Append exact text copies behind the original stable-ID MinHash input."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main(args):
    original = pq.read_table(args.input)
    id_column = original.schema.get_field_index("id")
    copies = [original]
    for replica in range(1, args.copies + 1):
        ids = pc.binary_join_element_wise(pa.scalar(f"replica-{replica}-"), original["id"], pa.scalar(""))
        copies.append(original.set_column(id_column, original.schema.field(id_column), ids))
    combined = pa.concat_tables(copies)
    if args.uid_stride is not None:
        if "__dj__uid" in combined.column_names:
            raise ValueError("--uid-stride requires a source without a UID column")
        uids = pa.array(range(0, len(combined) * args.uid_stride, args.uid_stride), type=pa.int64())
        combined = combined.append_column("__dj__uid", uids)
    pq.write_table(combined, args.output, row_group_size=2048)
    print(f"{len(combined)} rows including {len(original)} original rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--uid-stride", type=int, help="attach ordered integer UIDs with this spacing")
    args = parser.parse_args()
    if args.copies < 1:
        parser.error("--copies must be positive")
    if args.uid_stride is not None and args.uid_stride < 1:
        parser.error("--uid-stride must be positive")
    main(args)
