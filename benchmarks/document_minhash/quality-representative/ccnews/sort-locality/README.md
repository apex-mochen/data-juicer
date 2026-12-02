# Where score-presorted MinHash spends time

This replay uses the same 32,768-document [CC-News sample](../README.md) and quality heuristic as the preceding experiment. The score is carried in the Arrow struct field `quality.nonrepeat` to exercise the nested-field entry point in the upstream implementation.

The physical-order control writes the score-sorted Parquet before the clock starts. It uses the same stable descending score order as `topk_specified_field_selector`, so the subsequent MinHash reads in the same document order without following the selector's row-index mapping. Its reported recipe time excludes the preprocessing write. The full-session clock for every arm includes Python startup, Parquet load, operators, export, and shutdown. We measure each operator from the standalone executor log.

| Recipe | Median full-session rows/s | Median MinHash operator seconds | Median presort operator seconds |
| --- | ---: | ---: | ---: |
| Earliest-row MinHash | 1,227.05 | 21.505 | — |
| Score-based MinHash | 1,225.74 | 21.489 | — |
| Presort selector, then MinHash | 1,004.57 | 27.072 | 0.102 |
| Physically presorted input, then MinHash | 1,058.23 | 25.897 | Precomputed |

These are medians across three cycles. The score-based MinHash recipe completed 22.0% more input rows per second than the selector recipe and 15.8% more than the physically presorted input. Its sampled median process-tree RSS peak was 1,605 MiB vs. 1,574 MiB for the selector recipe. This experiment records throughput and output order benefits.

Ranking and materialized sorting preserve the same record set and sorted output order. Selection inside MinHash preserves input order and the same record set as both sorting arms. The identity and order digests are in [the results](results.json).

The four contiguous partitions for the original Parquet contained approximately 3.50M, 3.97M, 3.26M, and 3.89M Unicode words. After sorting, the partitions contained 2.54M, 2.36M, 5.15M, and 4.56M. The largest partition therefore went from 1.09 times the mean to 1.41 times the mean. This is a word-count proxy for workload, and the physical-order control preserves that skew while avoiding indirect Arrow row access.

## Reproduce

Use the software versions in the [parent replay](../README.md). The benchmark ran on Windows with four Data-Juicer processes. Use a checkout at the feature commit cited in the pull request.

```powershell
$checkout = "E:/replay/data-juicer"
$scripts = "E:/replay/benchmarks/document_minhash/quality-representative/ccnews"
$work = "E:/ccnews-sort-replay"
$env:PYTHONPATH = $checkout
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$scripts/prepare.py" "$work/fixture"
python "$scripts/sort-locality/replay.py" $checkout "$work/fixture/cc-news.parquet" --output "$work/run" --score-key quality.nonrepeat --include-presort --include-materialized --pairs 3 --workers 4
python "$scripts/sort-locality/collect.py" "$work/run" "$work/results.json"
```

Codex executed the full recipe and stage-timing comparison.
