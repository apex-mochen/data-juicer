# Standalone MinHash cache reuse after changing worker counts

The input text and hash settings determine MinHash signatures. The worker count controls how Datasets schedules hashing. The standalone operator now uses a one-worker fingerprint for the uncompressed, disk-backed signature cache while passing the actual worker count to the map. The fingerprint keeps the configured integer type so it can still find a one-worker cache written by the prior revision through the CLI. Earlier worker-specific keys with more than one worker require one new cache build when the canonical cache is absent.

## End-to-end results

Each arm seeds a fresh cache with two workers, then runs three more jobs with one, four, and two workers on the same Parquet input. The work directory changes between jobs. The table records wall time from CLI launch through Parquet loading, MinHash, retained and trace JSONL exports, and process exit. All jobs used a trace budget of 319. The 49,152-row input preserves the order of the original pinned QQP, GSM8K and Chinese PAWS-X mixture. The 16,384-row input adds a 2 KiB metadata field and exercises the signature-only cache layout.

| Input and Datasets version | Workers | Sessions per arm | CLI time, earlier → current | Signature cache, earlier → current |
| --- | ---: | ---: | ---: | ---: |
| 49,152 original rows, 4.8.4 | 2, cold seed | 3 | 11.137 → 10.957 s | 63.62 → 63.62 MB |
| 49,152 original rows, 4.8.4 | 1, after seed | 3 | 14.770 → 4.283 s | 127.25 → 63.62 MB |
| 49,152 original rows, 4.8.4 | 4, after replay | 3 | 8.393 → 5.401 s | 190.88 → 63.62 MB |
| 49,152 original rows, 4.8.4 | 2, same-count replay | 3 | 4.386 → 4.402 s | 190.88 → 63.62 MB |
| 16,384 wide rows, 4.7.0 | 2, cold seed | 1 | 7.257 → 7.290 s | 17.53 → 17.53 MB |
| 16,384 wide rows, 4.7.0 | 1, after seed | 1 | 8.505 → 4.328 s | 35.05 → 17.53 MB |
| 16,384 wide rows, 4.7.0 | 4, after replay | 1 | 6.667 → 4.252 s | 52.58 → 17.53 MB |
| 16,384 wide rows, 4.7.0 | 2, same-count replay | 1 | 4.843 → 4.770 s | 52.58 → 17.53 MB |

The table reports medians for the 49,152-row workload and individual times for the wide workload. The large input's warm replays with one and four workers gained 3.45× and 1.55× input throughput. The median interval from operator processing to clustering fell from 10.307 and 4.047 s, respectively, to 0.025 s in both replays. The candidate retained its original two shards throughout each run sequence. The control wrote seven after trying all three worker counts.

All 38 CLI sessions matched retained rows and trace JSONL byte for byte within their workload. The full source subset retained 45,545 rows, the wide subset retained 15,928 rows, and both exported 319 trace pairs.

## Resume and upgrade checks

For each workload, the replay created a partial cache containing one of the two seeded shards, then launched one-worker and four-worker CLI jobs against it concurrently. Both jobs completed. The existing shard kept its original file manifest and the restored shard matched the complete seed's SHA-256. A four-worker candidate job also reused the prior revision's one-worker key without rewriting or adding signature shards. The interval before clustering for those upgrade jobs was 0.022 s on Datasets 4.8.4 and 0.016 s on Datasets 4.7.0.

The focused suites passed 32 tests and six subtests on each Datasets version. The standalone runner collected and passed all 18 streaming-signature tests. The cache regression checks the original typed one-worker key, reuse at a different worker count, and invalidation when the MinHash window changes.

## Reproduce

Use the same data-juicer environment for both revisions. The runs used Windows 11, a Core i9-14900HX, Python 3.12.14, NumPy 2.2.6, PyArrow 26.0.1, and psutil 7.2.2. Use the [earlier PR head](https://github.com/apex-mochen/data-juicer/commit/23108c6f6991bff5f89e8f9d9a17419ddd8091bb) and the [worker-count change](https://github.com/apex-mochen/data-juicer/commit/42f0f81c1f25a74b3cd31b01d9bd5bef77c1e128). The corpus preparation uses the raw files pinned under [input preparation](README.md#prepare-inputs).

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python benchmarks/document_minhash/benchmark_minhash_cache_worker_counts.py `
  --before ../previous --after ../candidate --source ./multilingual.parquet `
  --output ./worker-cache-49k --rows 49152 --pairs 3 --check-recovery
```

To reproduce the wide-input comparison, use Datasets 4.7.0 in both checkouts and repeat with `--output ./worker-cache-wide --rows 16384 --payload-bytes 2048 --pairs 1`. The report records each CLI session, export checksums, and file paths, sizes, modification times, and schemas for the signature shards. [Raw measurements and cache manifests](results-minhash-cache-worker-counts.json)
