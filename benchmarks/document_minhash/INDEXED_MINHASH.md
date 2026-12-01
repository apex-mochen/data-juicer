# MinHash signatures after exact deduplication

The standalone exact deduplicator keeps the first occurrence of each hash. When those rows are noncontiguous, Datasets returns a logical view backed by an Arrow row-index table. MinHash now batches that view in logical order. The cross-batch repeat probe follows the same row indices when checking for reuse inside one worker's shard.

For eligible disk-backed, wide views, MinHash reads the selected texts and writes signature-only Arrow shards. It attaches the resulting signatures in physical row order while retaining the original logical row selection and payload buffers. The full-row path remains available for views whose backing table has more than four times as many rows as the logical view.

## Reproduction

The paired CLI measurements use two CPU workers on Windows with Python 3.12.14, Datasets 4.8.4 and PyArrow 26.0.1. Exact deduplication runs before standalone MinHash. Both trace budgets are 319. Each fixture uses two copies of 12,288 distinct texts from the [pinned QQP, GSM8K and Chinese PAWS-X mixture](README.md#prepare-inputs). Adjacent copies leave every other row after exact deduplication and exercise the indexed path. Separated copies keep a contiguous prefix and provide a control.

```powershell
python benchmarks/document_minhash/benchmark_indexed_minhash_workflow.py `
  --before ../exact-minhash-before --after ../exact-minhash-arrow-batches `
  --source ./multilingual.parquet --output ./exact-minhash-indexed `
  --pairs 4 --order adjacent --payload-bytes 2048
python benchmarks/document_minhash/benchmark_indexed_minhash_workflow.py `
  --before ../exact-minhash-before --after ../exact-minhash-projected `
  --source ./multilingual.parquet --output ./exact-minhash-projected `
  --pairs 4 --order adjacent --payload-bytes 8192 --projection
```

The first command disables operator-cache reuse for timed pairs and separately checks cross-version cache reuse in both directions. The second holds the reader and exact hashes warm and regenerates only the MinHash shards for each measured session. It records the Arrow shard schemas and sizes, and checks that both implementations reuse their own shard files on repeat. The CLI timer includes process launch, input loading, both operators, tracing and export. RSS sums the sampled process tree.

## Results

| Scenario | Median CLI time | Median input rows/s | Median MinHash operator time | Median peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Contiguous control, 2 KiB metadata, three pairs | 8.495 → 8.596 s | 2,893 → 2,859 | 2.827 → 2.856 s | 932.6 → 932.6 MiB |
| Indexed Arrow batches, 2 KiB metadata, four pairs | 8.678 → 8.596 s | 2,832 → 2,859 | 2.917 → 2.840 s | 966.3 → 961.8 MiB |
| Indexed signature-only cache, 8 KiB metadata, four pairs | 7.591 → 7.459 s | 3,238 → 3,295 | 3.023 → 2.978 s | 1,064.2 → 915.6 MiB |

On the 8 KiB case, the two MinHash Arrow shards went from 117,065,456 bytes to 13,145,888 bytes, an 88.8% reduction. One warm-cache replay per arm measured 4.590 and 4.657 seconds, with 522.8 and 596.0 MiB peak RSS, respectively. The projected path uses a distinct hash key from the legacy indexed full-row cache. The initial projection trial stopped when the local disk filled during export. The table uses the subsequent complete run.

All comparisons retained 12,288 rows after exact deduplication and 12,080 after MinHash. Within each fixture, the retained JSONL, 319 exact traces and 189 MinHash traces matched byte for byte. The indexed Arrow batches reused previously written full-row caches in both directions. The signature-only mode checked that the existing exact-hash shards stayed intact and that each arm reused its own MinHash shards.

The focused suites passed 34 tests with each of Datasets 4.7.0 and 4.8.4. The new regression covers reordered and repeated indices, unchanged payload buffers, exact signature bytes, and cache reuse.

The combined checkout with #1309, #1310, and #1313 passed 69 exact, MinHash, and trace tests on Datasets 4.8.4. Its one-pair 2 KiB pipeline replay also matched retained records and both trace exports byte for byte, and reused the projected shards on repeat. The broader document-operator pattern also ran four SimHash tests that could not import the optional Windows dependency; the 69-test count is for the focused suites.

[Contiguous control](results-minhash-contiguous-workflow.json) · [Indexed Arrow batches](results-minhash-indexed-batches.json) · [Indexed projection and cache schemas](results-minhash-indexed-projection.json) · [Combined CLI replay](results-minhash-indexed-integrated.json)

## Collision scanning on indexed signatures

The combined exact-to-MinHash workflow preserves its indexed view after attaching projected signatures. The previous collision scanner used the Python row path for that view. The follow-up encodes one physical Arrow band at a time and gathers the integer codes in logical row order, including repeated indices. It gathers optional UIDs in that same order. The row path covers very sparse, fragmented, and malformed backing columns.

```powershell
python benchmarks/document_minhash/benchmark_indexed_minhash_collisions.py `
  --before ../combined-before --after ../combined-after `
  --source ./multilingual.parquet --output ./indexed-minhash-collisions `
  --documents 16384 65536 --payload-bytes 2048 --workers 2 --pairs 4
```

The input contains adjacent pairs from the same pinned multilingual corpus. The exact operator retains the first row of each pair. Each measurement runs a fresh CLI process with the same reader, exact-hash, and projected MinHash caches populated by the warmup. The harness checks the collision path from the log and compares retained data, both trace files, and cache paths, sizes, and modification times. It measures clustering from the start of the collision scan to the duplicate-cluster count, with end-to-end wall time measured separately.

| Input rows | Rows after exact deduplication | Median clustering | Median full CLI | Median input rows/s | Median peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 16,384 | 0.128 → 0.027 s | 4.808 → 4.910 s | 6,821 → 6,675 | 492.9 → 499.1 MiB |
| 131,072 | 65,536 | 0.465 → 0.128 s | 6.444 → 5.841 s | 20,377 → 22,442 | 813.0 → 824.9 MiB |

The 16 timed CLI sessions produced identical retained records and both sets of 319 trace records within each workload. They all reused the exact and MinHash cache shards. In the larger workload, collision time fell by 72.6% and end-to-end throughput rose by 10.1%. The smaller workload reduced collision time and had a 2.1% lower median CLI throughput. The combined checkout passed 70 exact deduplication, MinHash, and trace tests on each of Datasets 4.7.0 and 4.8.4. The indexed regression exercises reordered and repeated rows, hidden null signatures, and unsigned UIDs above the signed 64-bit range.

[Per-run timings and checksums](results-minhash-indexed-collisions.json)
