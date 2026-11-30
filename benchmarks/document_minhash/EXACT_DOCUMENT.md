# Batch hashing for exact document deduplication

The standalone `document_deduplicator` hashes one text column with its existing MD5 normalization, stores the batch results as a hash-only Arrow column, and attaches it to the original dataset. Full-text normalization, selection of the first row per digest, and duplicate trace sampling use the existing rules. Custom formats, indexed row order, precomputed hashes, nullable text, and compressed caches use the existing row mapper. With `skip_op_error` enabled, a failed batch retries through that mapper so an invalid row can be skipped without dropping the valid rows in its batch.

The control is upstream `dbff2b3bea7a96c33ab2de163f89c269deab060b`. The candidate is [the submitted revision](https://github.com/apex-mochen/data-juicer/commit/bd532b87b5f0c5565ab891a7dee6aa5671efa679). Both ran the ordinary Data-Juicer CLI with two CPU workers on Windows, Python 3.12.14, Datasets 4.8.4, and Arrow 26.0.1. The run starts at process launch and ends after the retained and trace JSONL files are exported. Peak memory is the sampled process-tree RSS.

The input uses the [pinned QQP, GSM8K and Chinese PAWS-X mixture](README.md#prepare-inputs). The source-order case uses all 97,032 rows without injecting repeats. The wide case uses 24,576 distinct source texts with two separated copies and a 16 KiB passthrough field. Both use a trace budget of 319 and fix the Python hash seed to zero for byte-level comparison of the existing trace output ordering. Raw files use fresh Parquet reader caches, shared only between the first and second CLI sessions on the wide case.

```powershell
python benchmarks/document_minhash/benchmark_exact_document.py `
  --before ../data-juicer-main --after ../data-juicer-exact-projected `
  --source ./multilingual.parquet --output ./exact-source `
  --documents 97032 --pairs 3 --workers 2
python benchmarks/document_minhash/benchmark_exact_document.py `
  --before ../data-juicer-main --after ../data-juicer-exact-projected `
  --source ./multilingual.parquet --output ./exact-wide `
  --documents 24576 --copies 2 --order separated --payload-bytes 16384 --pairs 3 --workers 2 --warm
```

The benchmark retains hashes, file sizes and trace counts for both exports. It also records the hash-cache filenames, sizes and modification times after each wide-data CLI session. The reader cache files are outside the hash-cache size comparison. The old whole-row cache and the new hash-only cache have distinct fingerprints.

| CLI workload | Median time | Median input rows/s | Median processing and tracing | Median peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 97,032 source rows, operator caching disabled | 17.640 → 7.435 s | 5,501 → 13,050 | 11.605 → 1.888 s | 1,546 → 899 MiB |
| 49,152 wide rows, first session | 15.828 → 8.225 s | 3,105 → 5,976 | 8.709 → 1.897 s | 2,735 → 1,221 MiB |
| 49,152 wide rows, second session | 15.208 → 5.789 s | 3,232 → 8,491 | 8.867 → 0.124 s | 2,340 → 765 MiB |

The benchmark ran three alternating pairs at each workload size. Across all 18 completed CLI sessions, both JSONL files matched byte for byte within each workload. The original source workload retained 94,563 rows. The wide case retained 24,576 rows. Both traced 319 groups.

Across the three cold wide pairs, the hash cache occupied 840,268,864 bytes per control and 1,778,512 bytes per candidate. All three second sessions on the candidate reused their two original hash files. The control wrote two more hash files in each second session. The second-session timings reflect that observed cache behavior. [Raw timings and output checksums](results-exact-document-projected.json)

The standalone runner passed seven exact-document tests on Datasets 4.8.4. The exact and MinHash document suites passed 17 tests on Datasets 4.7.0. The [compatibility checkout](https://github.com/apex-mochen/data-juicer/commit/7f9b555be977a2e93e3871640a1fd8b6dab66b20) passed 43 tests with both [#1227](https://github.com/datajuicer/data-juicer/pull/1227) and [#1283](https://github.com/datajuicer/data-juicer/pull/1283) applied. The hash hook merges cleanly with #1283. For #1227, the integration resolves the overlapping base method while carrying its single-worker option into both exact hashing paths.

## Trace selection with a 319-pair budget

The follow-up compares the previous [#1313 head](https://github.com/datajuicer/data-juicer/pull/1313) (`0d32a99`) with the trace selection patch. It counts occurrences in first-seen order, keeps each group's first row, and selects the largest duplicate groups within the trace budget. The sample for each selected group contains its first two rows. Equal group sizes keep the prior first-seen tie-break at the budget boundary.

The two workloads are the original 97,032-row corpus and a controlled 388,128-row expansion of that corpus. The expansion appends a distinct text suffix to each of three additional copies. This preserves within-copy duplicates while increasing the number of unique texts. It retains 378,252 rows. The original retains 94,563 rows. Both emit 319 trace records.

```powershell
python benchmarks/document_minhash/benchmark_exact_trace_budget.py `
  --before ../exact-trace-before --after ../exact-trace-after `
  --source ./multilingual.parquet --output ./exact-trace-confirmation `
  --copies 4 --workers 2 --pairs 5 --trace-budget 319
```

A warmup outside the comparison populates the reader and projected hash caches for each workload. Subsequent alternating pairs run in separate CLI processes and reuse the same caches. The timer covers process launch through reader load, deduplication, tracing, and JSONL export. The operator timer comes from the Data-Juicer log. Peak process-tree RSS is sampled every 50 ms. The benchmark compares hash-shard manifests and verifies byte-identical retained and trace JSONL against the warmup. Trace comparisons use `PYTHONHASHSEED=0`.

| Input | Median CLI time | Median rows/s | Median operator time | Median peak RSS | Slowest CLI |
| --- | ---: | ---: | ---: | ---: | ---: |
| 97,032 original rows | 4.480 → 4.414 s | 21,657 → 21,983 (+1.5%) | 0.197 → 0.116 s | 420.4 → 395.4 MiB | 6.141 → 5.374 s |
| 388,128 expanded rows | 7.026 → 6.562 s | 55,241 → 59,144 (+7.1%) | 0.808 → 0.439 s | 590.4 → 480.4 MiB | 8.394 → 8.657 s |

All 20 timed CLI sessions in the confirmation run matched the corresponding warmup exports and reused the populated hash shards. A separate three-pair trial on the expanded input measured a 4.6% median throughput increase and a 110.1 MiB reduction in median peak RSS. The large confirmation workload improved median throughput and had a 0.26 s slower maximum. These measurements cover Windows with warm caches, two CPU workers, Python 3.12.14, Datasets 4.8.4, and PyArrow 26.0.1.

All nine exact-document tests passed with Datasets 4.7.0 and 4.8.4 using the standalone runner. The trace-limit regression covers frequency ranking, first-seen tie-breaking, first-two-row sampling, and retained order with tracing disabled.

[Five-pair confirmation, per-session checksums and timings](results-exact-trace-budget.json) · [Three-pair trial](results-exact-trace-budget-trial.json)
