"""Hash every band in UID order for the benchmark's MinHash fixture."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from datasets import disable_caching


def main(checkout, source):
    sys.path.insert(0, str(checkout.resolve()))
    from data_juicer.core.data import NestedDataset
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
        DocumentMinhashDeduplicatorWithUid,
    )
    from data_juicer.utils.constant import HashKeys

    disable_caching()
    source_table = pq.read_table(source, columns=["text", HashKeys.uid])
    dataset = NestedDataset.from_dict(source_table.to_pydict())
    op = DocumentMinhashDeduplicatorWithUid(
        tokenization="character",
        window_size=10,
        num_permutations=128,
        jaccard_threshold=0.7,
        auto_op_parallelism=False,
        num_proc=2,
    )
    mapped = op.run(dataset, reduce=False)
    if not mapped.data.column(HashKeys.uid).equals(source_table.column(HashKeys.uid)):
        raise AssertionError("UID order changed during signature mapping")

    signatures = mapped.data.column(HashKeys.minhash)
    digest = hashlib.sha256()
    for start in range(0, len(signatures), 1024):
        rows = signatures.slice(start, 1024).to_pylist()
        digest.update(b"".join(band for row in rows for band in row))
    print(
        json.dumps(
            {
                "rows": len(mapped),
                "bands_per_row": op.num_bands,
                "bytes_per_band": op.num_rows_per_band * 8,
                "signature_sha256": digest.hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    main(args.checkout, args.source)
