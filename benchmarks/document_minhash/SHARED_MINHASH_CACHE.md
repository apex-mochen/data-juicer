# Shared cache publication for standalone MinHash

[Data-Juicer #1283](https://github.com/datajuicer/data-juicer/pull/1283) reuses a logical fingerprint across CLI sessions. When two jobs use the same empty reader cache, both can reach the initial shard check before either publishes. On Windows, one job can then try to replace an Arrow file that the other job already mapped. The original revision reproduced WinError 183 and WinError 1224 during publication. The follow-up holds a file lock during the shard check and publication, using the existing fingerprint for the lock and the Arrow shard names.

## Standalone CLI

The control is [`cdd3e99`](https://github.com/apex-mochen/data-juicer/commit/cdd3e997eab6b315853b5318b362274ce7677466). The candidate is [`23108c6`](https://github.com/apex-mochen/data-juicer/commit/23108c6f6991bff5f89e8f9d9a17419ddd8091bb). Both ran on Windows with Python 3.12.14, Datasets 4.8.4, PyArrow 26.0.1 and two workers per job. The input uses the [pinned QQP, GSM8K and Chinese PAWS-X mixture](README.md#prepare-inputs), with 4,096 distinct source rows copied twice in separated order. The wide case adds a 2 KiB metadata field. The trace budget is 319.

| Workload | Concurrent jobs per revision | Original publication failures | Locked publication failures | Cache layout |
| --- | ---: | ---: | ---: | --- |
| 8,192 narrow rows | 6 | 2 | 0 | Input columns and signature |
| 8,192 rows with 2 KiB metadata | 6 | 2 | 0 | Signature column only |

All 12 locked jobs completed. Each pair shared a single set of two Arrow shards. Completed sessions matched retained and trace JSONL bytes across revisions within each workload. Each exported 4,083 retained rows and 319 trace records. For both layouts, a separate serial replay seeded the cache with the original revision and verified that the updated revision reused the same files, schemas, sizes and modification times. The process timings are recorded to reproduce the workload. The comparison measures successful publication and output equivalence.

```powershell
python benchmarks/document_minhash/verify_shared_minhash_cache.py `
  --checkout ../minhash-before --source ./multilingual.parquet --output ./minhash-unlocked `
  --documents 4096 --workers 2 --pairs 3 --record-race
python benchmarks/document_minhash/verify_shared_minhash_cache.py `
  --checkout ../minhash-after --previous ../minhash-before `
  --source ./multilingual.parquet --output ./minhash-locked `
  --documents 4096 --workers 2 --pairs 3
```

## Exact deduplication followed by MinHash

The [integration checkout](https://github.com/apex-mochen/data-juicer/commit/930cd40251338443cd051329e680879f7eff63b7) combines #1283 with the exact-document cache changes in [#1313](https://github.com/datajuicer/data-juicer/pull/1313) and the single-worker behavior in [#1227](https://github.com/datajuicer/data-juicer/pull/1227). On the 8,194-row fixture, all six concurrent jobs completed. Each pair created two MD5 shards and two MinHash shards. The retained rows and both trace exports matched main byte for byte under the same normalization settings in all 16 serial and concurrent integration sessions.

```powershell
python benchmarks/document_minhash/verify_exact_document_workflow.py `
  --before ../data-juicer-main --after ../exact-projected --combined ../exact-plus-minhash-lock `
  --source ./multilingual.parquet --output ./minhash-exact-chain `
  --documents 4096 --workers 2 --concurrent-pairs 3 --concurrent-checkout combined
```

The standalone runner passed 18 streamed-signature cases on Datasets 4.8.4. The targeted MinHash suites passed 35 cases on 4.7.0, and the integration passed 44 focused tests. [Session measurements, cache manifests and checksums](results-shared-minhash-cache.json)
