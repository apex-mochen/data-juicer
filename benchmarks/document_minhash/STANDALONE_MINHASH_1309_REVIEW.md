# Standalone MinHash trace review for PR #1309

This comparison uses the current PR head by itself against current upstream main. The input is the pinned QQP, GSM8K, and Chinese PAWS-X mixture in original prepared source order. Each original record appears once. The UID variant uses sparse descending 64-bit UIDs. Both variants use 128 character MinHash permutations, a shingle length of 10, and a Jaccard threshold of 0.7, following the recipe in [issue #879](https://github.com/datajuicer/data-juicer/issues/879).

Two CPU workers and a fresh Parquet reader cache were used in every session. Operator caching was disabled. The trace budget was 10¹² groups. Wall time includes process startup, input loading, hashing, clustering, tracing, both JSONL exports, and process exit. Paired sessions alternated arm order. The table reports medians.

| Workload | Datasets | Pairs | Full CLI, main → PR | Input rows/s, main → PR | Trace sampling and selection, main → PR |
| --- | --- | ---: | ---: | ---: | ---: |
| UID, 4,096 rows | 4.8.4 | 3 | 22.717 → 7.128 s | 180 → 575 | 15.959 → 0.015 s |
| UID, 8,192 rows | 4.8.4 | 2 | 70.342 → 7.591 s | 116 → 1,079 | 62.631 → 0.029 s |
| UID, 4,096 rows | 4.7.0 | 3 | 23.131 → 6.576 s | 177 → 623 | 16.197 → 0.016 s |
| Positional, 97,032 rows | 4.8.4 | 2 | 33.327 → 31.940 s | 2,915 → 3,038 | 0.600 → 0.185 s |

All twenty paired sessions produced byte-identical retained and trace JSONL within their workload. The 4,096-row outputs also matched across Datasets versions. Whole-session peak RSS was close across arms. The full positional dataset had a median peak process-tree RSS of 1,840.44 → 1,834.53 MiB. Its largest observed speedup was in the trace phase, while median end-to-end throughput increased 4.2%.

On 97,032 input rows the UID PR head completed one session in 35.906 s at 2,702 rows/s. The source audit verified that all 85,180 retained rows preserved source order, all retained and traced payloads matched the source records, and each of the 6,892 trace pairs linked one retained representative to a discarded row with a larger UID. This one-arm observation provides scale and output checks.

On the PR head, 56 targeted tests and 12 subtests passed with each Datasets version, covering MinHash, legacy document deduplication, and the tracer. The repository's standalone runner also passed its six MinHash trace tests. The broader SimHash run needed the `simhash-pybind` extension and failed to build it on this Windows host. Running one of the affected tests on upstream main reproduced the missing-compiler failure.

The two version checks use identical Parquet inputs and the same operator settings. Both Datasets versions take the baseline scalar UID access through Datasets' column projection once per indexed row. The PR scans the UID column in batches and records the row positions needed for the trace while selecting survivors. Doubling input from 4,096 to 8,192 rows at Datasets 4.8.4 raised the baseline post-clustering phase from 15.959 s to about 62.6 s. The PR kept that phase within 30 ms in these cases. The regular positional operator has a separate row-selection path.

## Reproduce

Use Windows Python 3.12.14, NumPy 2.2.6, PyArrow 26.0.1, and psutil 7.2.2 with the same Datasets version in both checkouts. The runs used a Core i9-14900HX and capped OMP, OpenBLAS, and MKL at one thread per process. Check out the exact [upstream main](https://github.com/datajuicer/data-juicer/commit/dbff2b3bea7a96c33ab2de163f89c269deab060b) and [PR head](https://github.com/apex-mochen/data-juicer/commit/9aa3c3e41f2ef3bdd40861a55012905bb7482b09) in separate directories. Get the raw Parquet and JSONL files pinned under [input preparation](README.md#prepare-inputs).

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../main --after ../pr-1309 --output ./uid-4096-datasets484 `
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet `
  --documents 4096 --copies 1 --order source --with-uid --workers 2 `
  --pairs 3 --trace-num 1000000000000 --fresh-reader-cache
```

Use fresh output directories for each workload:

- For 8,192 UID rows, pass `--documents 8192 --pairs 2`.
- For the minimum-version experiment, run the 4,096-row command in a Datasets 4.7.0 environment.
- For the full source in the positional operator, omit `--with-uid` and pass `--documents 97032 --pairs 2`.
- For the full source in the UID operator, point `--before` at the PR checkout, omit `--after`, and pass `--documents 97032 --pairs 1`. The one-arm runner places the observed metrics under its `before` key.

The runner writes its run measurements and output hashes to `benchmark.json`. [Recorded runs, retained and trace digests, and source audit](results-standalone-minhash-1309-review.json)
