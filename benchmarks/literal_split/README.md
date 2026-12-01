# Fused word splitting on long and ordinary text

The native split skips the normalization copy when the string has at least 1,048,576 characters and contains an enabled newline or tab separator. Those long inputs use the original regex split. The other inputs keep the native literal split. The cutoff is in Python characters.

The long-document replay creates a 24 MiB ASCII string with one newline and one tab before starting `tracemalloc`. It exercises `FusedFilter.compute_stats_batched` with `WordsNumFilter` and records the peak additional Python allocations across three measured runs. The ordinary workload runs one CPU worker over 6,000 rows from the pinned multilingual mixture used in the Data-Juicer MinHash benchmarks. It fuses word count and word repetition, filters the dataset, and exports it to JSONL. Timings are medians from five repeated runs with rotated arm order.

| Metric | Upstream regex | Previous PR | Revised PR |
| --- | ---: | ---: | ---: |
| 24 MiB document, peak traced allocations | 24.01 MiB | 48.00 MiB | 24.01 MiB |
| 24 MiB document, word count | 3 | 3 | 3 |
| Ordinary texts, filter and export | 5.816 s | 5.740 s | 5.768 s |

The ordinary exports match byte for byte across all arms. The Python allocation metric excludes native memory and input construction.

## Reproduction

The measurements used Python 3.12.14, Windows, and PyAV 13.1.0. The shared runtime came from `dbff2b3bea7a96c33ab2de163f89c269deab060b` with the `op_fusion.py` and `words_num_filter.py` sources from the original PR head. From the benchmark branch, save the two comparison versions and run the harness from the common runtime with the revised helper loaded.

```sh
git show 406ade24258b19c062f36bd36b104829e07e3ec7:data_juicer/ops/common/helper_func.py > /tmp/split-upstream.py
git show ec088d9c0eb78fbbe70a4cb9141fa3c22f219123:data_juicer/ops/common/helper_func.py > /tmp/split-previous.py
PYTHONPATH=. python benchmarks/literal_split/benchmark_literal_split.py \
  --upstream /tmp/split-upstream.py --previous /tmp/split-previous.py \
  --source ./multilingual.parquet --output /tmp/literal-split-results.json
```

[Per-run timings and checksums](results.json) · [Corpus preparation](https://github.com/apex-mochen/data-juicer/blob/8adea05684a7eb667536803df407b0dd1ca24ce0/benchmarks/document_minhash/README.md#prepare-inputs)
