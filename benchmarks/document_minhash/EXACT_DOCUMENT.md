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

## Shared cold cache and pipeline compatibility

Two standalone CLI jobs sharing an empty reader cache exposed a Windows write race on the original PR head. Both attempted to publish the same projected Arrow shard. One exited with WinError 183 followed by WinError 1224 while the other held the shard open. The follow-up locks the cache key across the shard check and publication. It derives the key from the projected dataset fingerprint and canonical normalization settings, so independently launched jobs agree on the key.

Use the same multilingual Parquet input as above and run:

```powershell
python benchmarks/document_minhash/verify_exact_document_workflow.py `
  --before ../data-juicer-main --after ../data-juicer-exact-projected `
  --combined ../data-juicer-exact-and-minhash `
  --source ./multilingual.parquet --output ./exact-shared-cache-workflow `
  --documents 4096 --workers 2 --concurrent-pairs 3
```

The fixture has 8,194 rows, including two rows that exact deduplication merges only when normalization is enabled. Each job chains exact document deduplication and MinHash. It compares the retained JSONL and both trace JSONL files against upstream with the same settings.

- Ten serial sessions covered the original path, upgrade, two normalization settings, switch back to the prior settings, rollback to main, and the integrated #1227 / #1283 path. Each mode retained the same records in the same order across checkouts. The literal and normalized modes retained 4,080 and 4,079 rows respectively. Each session emitted 319 exact trace groups and 18 MinHash trace groups.
- All six concurrent jobs in three independently initialized cold cache directories completed. The two jobs in each pair shared one set of two projected shards. All 16 sessions produced byte-identical retained and trace JSONL within their mode.
- The new cache key created two projected shards on the first upgraded run of the original 49,152-row wide fixture. The previous two shards kept their paths, sizes, and modification times. The next run reused the new shards and took 5.725 s. Both new sessions matched the prior retained and trace exports byte for byte.

The final branch passed eight exact tests in the standalone runner on Datasets 4.8.4 and 18 exact and MinHash tests on 4.7.0. The [combined checkout](https://github.com/apex-mochen/data-juicer/commit/f80590ce966a6eb3a655671b99664ba1ec841cc3) passed 44 focused tests. [Session results, cache manifests and checksums](results-exact-document-workflow.json)
