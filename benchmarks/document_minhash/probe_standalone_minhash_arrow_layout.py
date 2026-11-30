"""Measure how Arrow record batch size affects standalone UID MinHash clustering."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, disable_caching

from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.base_op import Deduplicator
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
    DocumentMinhashDeduplicatorWithUid,
)
from data_juicer.utils.constant import HashKeys


def summarize_chunks(dataset):
    table = dataset.data.table
    return {
        column: {"chunks": table[column].num_chunks, "bytes": table[column].nbytes}
        for column in (HashKeys.uid, HashKeys.minhash)
    }


def trace_ids(groups):
    return [(index, [row[HashKeys.uid] for row in rows]) for index, rows in groups.items()]


def main(args):
    disable_caching()
    with pq.ParquetFile(args.input) as parquet:
        first_rows = next(parquet.iter_batches(batch_size=args.rows))
    source = NestedDataset(Dataset(pa.Table.from_batches([first_rows])))
    operator = DocumentMinhashDeduplicatorWithUid(
        tokenization="character",
        window_size=10,
        num_permutations=128,
        jaccard_threshold=0.7,
        auto_op_parallelism=False,
        num_proc=1,
    )
    # Both paths use the same input and operator so that only mapping differs.
    with patch.object(DocumentMinhashDeduplicator, "_map_hashes", Deduplicator._map_hashes):
        scalar = operator.run(source, reduce=False)
    batched = operator.run(source, reduce=False)
    if not scalar.data.table.equals(batched.data.table):
        raise ValueError("Hash mapping changed Arrow values")

    # Repack the same buffers into each layout before timing the same process().
    packed = batched.data.table.combine_chunks()
    max_batch_sizes = {"one_row": 1, "128_rows": 128}
    layouts = {
        name: NestedDataset(Dataset(pa.Table.from_batches(packed.to_batches(max_chunksize=size)), info=batched.info))
        for name, size in max_batch_sizes.items()
    }
    results = {name: [] for name in layouts}
    expected = None
    for pair in range(args.pairs):
        for name in layouts if pair % 2 == 0 else reversed(layouts):
            started = perf_counter()
            retained, groups = operator.process(layouts[name], show_num=len(source))
            results[name].append(perf_counter() - started)
            result = retained.to_list(), trace_ids(groups)
            if expected is None:
                expected = result
            if expected != result:
                raise ValueError(f"Outputs changed in pair {pair} for {name}")

    args.output.write_text(
        json.dumps(
            {
                "rows": len(source),
                "map_results": {"scalar": summarize_chunks(scalar), "batched": summarize_chunks(batched)},
                "layout_probe": {
                    name: {
                        "chunks": summarize_chunks(dataset),
                        "process_seconds": results[name],
                        "median_process_seconds": median(results[name]),
                    }
                    for name, dataset in layouts.items()
                },
                "retained_rows": len(expected[0]),
                "trace_groups": len(expected[1]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--pairs", type=int, default=3)
    options = parser.parse_args()
    if min(options.rows, options.pairs) < 1:
        parser.error("Row and pair counts must be positive")
    main(options)
