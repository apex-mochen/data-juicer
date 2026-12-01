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

## Reuse indexed MinHash signatures across seeds and worker counts

The public CLI uses the built-in random selector to oversample 8,192 physical records
from the pinned QQP, GSM8K, and Chinese PAWS-X mixture into 12,288 logical rows. Each
session first selects a full seeded permutation and then repeats half of it. The
Parquet fixture includes a 2 KiB payload per row and two copies of the original text
within each record. The MinHash recipe uses 64 permutations and a trace budget of 319.

Both the control `6a8672e` and candidate `b1d2a61` accept the reordered complete Python
format list and write signature-only Arrow shards. The candidate computes a stable
map key from the selected physical rows and keeps the input's logical indices on
reattachment. The existing worker-independent key continues to apply.

Each of three alternating pairs starts from a fresh cache with seed 17 and two workers.
The second CLI session uses seed 47 and four workers with the first session's cache.
Wall time covers startup, Parquet reads, sampling, deduplication, tracing, export, and
exit. Both arms write two signature shards in the first session. Each control replay
writes four additional shards. Each candidate replay uses the same two paths, sizes,
and modification timestamps from the first session.

| Session | Control median | Candidate median | Input throughput change | MinHash median | Peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold | 8.560 s | 6.795 s | +26.0% | 3.084 → 2.699 s | 945.6 → 938.7 MiB |
| reseeded | 6.962 s | 4.252 s | +63.7% | 2.711 → 0.156 s | 1266.3 → 420.6 MiB |

Within each seed, all retained and trace JSONL outputs matched byte for byte, with
8,014 retained rows and 319 trace records. The seeds can retain different
representatives. Thirty targeted tests passed on Datasets 4.7.0 and 4.8.4.

```bash
python benchmarks/document_minhash/benchmark_reshuffled_minhash.py \
  --before ../format-control --after ../physical-signatures --source ./multilingual.parquet \
  --output ./minhash-reshuffled --pairs 3
```

[Per-run timings, signature shard manifests, and output checksums](results-minhash-reshuffled-cache.json)

## Replay sampling, exact deduplication, and MinHash together

The standalone CLI oversamples 8,192 physical rows to 12,288 logical rows, then
runs exact deduplication, MinHash, tracing, and full JSONL export. Each row carries
a 2 KiB payload. The [pinned multilingual corpus](README.md#prepare-inputs)
supplies the texts. Each fixture adds 512 near-copy variants with unique suffixes.
The changing-representative fixture also uses 1,024 repeated original texts at
distinct physical positions. The second seed replaces 493 of the 7,168 physical
representatives kept by exact deduplication. The stable fixture keeps the same
8,192 representatives in a different order.

Each comparison uses three pairs, with the arm order alternated. Each arm starts
with a fresh cache at seed 17 and two workers, then starts a new CLI process with
seed 47, four workers, and the same cache. The timer spans launch, input reads,
all operators, trace writing, export, and exit. The runs used Windows, Python
3.12.14, Datasets 4.8.4, and PyArrow 26.0.1, with
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.

| Comparison | Cold CLI median | Reseeded CLI median | Reseeded rows/s | Reseeded MinHash median | Reseeded peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable representatives, projected control to physical-row reuse | 8.602 → 9.516 s | 8.626 → 4.313 s | 1,424 → 2,849 | 2.456 → 0.128 s | 1,256.8 → 414.0 MiB |
| Changing representatives, projected control to physical-row reuse | 9.080 → 8.559 s | 9.606 → 6.957 s | 1,279 → 1,766 | 2.381 → 2.478 s | 1,255.1 → 1,246.8 MiB |
| Changing representatives, physical-row reuse to identical-text reuse | 8.479 → 8.536 s | 7.060 → 5.012 s | 1,741 → 2,452 | 2.456 → 0.130 s | 1,246.7 → 411.7 MiB |

Physical-row reuse preserves the exact-hash shards in both fixtures. Its MinHash
replay writes four new shards when the physical representatives change. The
identical-text path looks up the first backing row in the prior exact-hash group
and uses its signature only when the original texts match byte for byte. In all
three runs it reused both initial MinHash shards with unchanged paths, sizes, and
timestamps. Cold median throughput for this follow-up was 0.7% lower. The slowest
reseeded run in each arm of the follow-up was 7.739 s and 6.290 s, respectively.

Within each fixture and seed, all paired runs produced byte-identical retained
JSONL and both separately budgeted 319-record trace files. The changing fixture
retained 6,555 rows after MinHash at seed 47. A regression also checks that rows
with the same lowercased exact hash still receive distinct MinHash signatures
when the raw case differs and MinHash is case-sensitive. The new contiguous
physical-row tests exercise repeated logical indices over a contiguous physical
subset on Datasets 4.7.0 and 4.8.4.

For reproduction, create three integrated checkouts by merging the listed
MinHash and exact revisions and then merging upstream main `be927387` in each.
The final PR head has the same production code as the measured follow-up and
includes an additional contiguous-row regression.

| Checkout | MinHash revision | Exact revision |
| --- | --- | --- |
| Projected control | `6a8672e` | `881e8c9` |
| Physical-row reuse | `b1d2a61` | `1cd7d74` |
| Identical-text reuse | `823c11b` | `a25bd6e` |

```bash
python benchmarks/document_minhash/benchmark_reshuffled_dedup_pipeline.py \
  --before ../projected-control --after ../physical-row-reuse --source ./multilingual.parquet \
  --output ./two-stage-cache --pairs 3
python benchmarks/document_minhash/benchmark_reshuffled_dedup_pipeline.py \
  --before ../physical-row-reuse --after ../identical-text-reuse --source ./multilingual.parquet \
  --output ./two-stage-representatives --cohort changing --pairs 3
```

[Both physical-row fixtures](results-two-stage-dedup-cache.json) · [Representative reuse pairs](results-two-stage-dedup-representatives.json)

## Scan Arrow bands after reordering the dataset format

The standalone executor accepts an existing Datasets dataset with every column
explicitly listed in a different Python format order. Exact deduplication and
projected MinHash preserve that format and the indexed view. The previous
collision scanner compared the format column list with the schema list and fell
back to Python when the two orders differed. Comparing membership restores the
Arrow scanner for complete formats. A format that masks columns still follows
the Python path.

The benchmark loads Parquet through the normal dataset builder and reverses the
full Python format list before passing the dataset to `DefaultExecutor.run`.
It uses 131,072 physical rows, adjacent copies of 65,536 distinct documents from
the pinned multilingual source, with 768 bytes of metadata per row. All four
alternating pairs share the same reader, exact-hash, and MinHash caches. The
tested revisions differ only in the collision format guard. Wall time includes
process startup, the dataset builder, both deduplicators, both trace exports,
the final JSONL export, and process exit. Runs used two workers on Windows,
Python 3.12.14, Datasets 4.8.4, PyArrow 26.0.1, and one thread per BLAS/OpenMP pool.

| Median metric | Ordered-list guard | Column-membership guard |
| --- | ---: | ---: |
| Collision scan | 0.395 s | 0.100 s |
| Full MinHash operator | 0.589 s | 0.292 s |
| End-to-end wall time | 4.861 s | 4.316 s |
| Input rows per second | 27,025 | 30,474 |
| Sampled process-tree peak RSS | 542.3 MiB | 533.3 MiB |

The collision scan was faster in every pair. The slowest end-to-end times were
6.086 s and 6.361 s, respectively. All runs retained the same 65,536 exact and
60,582 final rows with byte-identical ordered output and 319 trace rows for each
operator. The cache shard paths, sizes, and modification times also matched.
The indexed regression checks reordered and repeated indices, hidden nulls, and
unsigned UIDs above the signed 64-bit range.

The candidate combines #1310 `fe33f9b`, #1283 `823c11b`, and #1313 `a25bd6e`
on main `be927387`. To recreate the control, use the same stack and compare the
two column lists directly in `_cluster_dataset`.

```bash
python benchmarks/document_minhash/benchmark_indexed_minhash_collisions.py \
  --before ../ordered-list-control --after ../column-membership-stack --source ./multilingual.parquet \
  --output ./formatted-collision-scan --documents 65536 --payload-bytes 768 --workers 2 --pairs 4 --reorder-format
```

[Paired timings, dispatch paths, and output checksums](results-minhash-reordered-format.json)

## Stream traces after indexed MinHash clustering

#1309 keeps trace selection separate from collision scanning, so the batching,
projection, Arrow scan, and trace changes can merge independently. The trace
reader uses single-row access when the Python format has no visible columns.
The regression selects only the signature column, which leaves no visible
columns once the operator removes the signature before tracing.

The control is the complete #1283, #1310, and #1313 stack used above. The
candidate adds #1309 `40b96f1`. Each budget uses four alternating pairs on the
same 131,072 input rows. Each fresh process uses the reordered Python format,
the same reader and signature caches, two workers, and the same Arrow collision
path. Wall time covers startup, loading, both deduplicators, both trace exports,
and the final export. The post-clustering timer covers survivor selection, trace
reading, and trace serialization through the end of the MinHash operator.

| Budget per operator | Actual exact / MinHash trace rows | Post-clustering median | End-to-end median | Input throughput | Peak sampled RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 319 | 319 / 319 | 0.088 → 0.063 s | 4.579 → 3.965 s | +15.5% | 533.0 → 532.3 MiB |
| 4,096 | 4,096 / 3,346 | 0.433 → 0.180 s | 5.597 → 4.578 s | +22.3% | 541.6 → 537.5 MiB |

Median collision scanning stayed within 0.099–0.103 seconds. At budget 319,
the slowest full run went from 5.015 to 4.562 seconds. At budget 4,096, it went
from 6.682 to 4.896 seconds. All 16 measured exports had the same 60,582 ordered
rows. For each budget, both trace outputs were byte-identical across all runs.
All four cache shards kept their paths, sizes, and modification times.
The standalone trace and tracer suites passed 36 tests, and the integrated
stack passed 88 tests, on each of Datasets 4.7.0 and 4.8.4.

Use the 65,536-document fixture generated in the preceding benchmark. Apply
#1309 on top of the integrated column-membership checkout for the candidate.
The script also works with a fresh cache directory. Its warmup populates the
reader and operator caches before measurements.

```bash
python benchmarks/document_minhash/benchmark_integrated_minhash_trace.py \
  --before ../column-membership-stack --after ../streaming-trace-stack \
  --source ./formatted-collision-scan/65536/input.parquet --cache ./trace-cache \
  --output ./integrated-trace --budgets 319 4096 --pairs 4
```

[Individual timings, trace counts, and output checksums](results-integrated-minhash-trace.json)
