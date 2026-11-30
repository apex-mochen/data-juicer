# Bounded collision links for standalone MinHash

The Arrow scan batches collision link selection and conversion to Python at 10,000 rows. This limits temporary index arrays and Python object lists for dense bands. The dictionary, first matching row, minimum UID, link order, and trace sampling semantics remain the same. A regression covers a transitive link across the batch boundary with unsigned UIDs.

## End-to-end comparison

Both workloads use the standalone UID recipe with two CPU workers, the same prepared Parquet source and reader cache throughout each comparison, operator caching disabled, and a trace budget of 319. Each workload ran two alternating A/B groups on Windows 11 with Python 3.12.14, Datasets 4.8.4, PyArrow 26.0.1, NumPy 2.2.6, and psutil 7.2.2. The table shows medians. The full CLI measurement runs from startup to process exit. RSS samples cover the process tree.

| Workload | Scan | Full CLI (s) | Collision scan (s) | Collision peak RSS (MiB) | Whole-job peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,500,000 rows, 30 separated sweeps of 50,000 texts | Row scan | 40.889 | 10.477 | 2,349.4 | 2,349.4 |
| 1,500,000 rows, same input | Previous Arrow scan | 34.565 | 4.038 | 2,472.9 | 2,472.9 |
| 1,500,000 rows, same input | Bounded link batches | 34.870 | 4.150 | 2,387.1 | 2,388.3 |
| 97,032 original multilingual rows | Previous Arrow scan | 15.270 | 0.259 | 539.8 | 920.9 |
| 97,032 original multilingual rows | Bounded link batches | 15.338 | 0.243 | 538.9 | 923.0 |

On the repeated input, limiting the conversion reduced whole-process-tree peak RSS by **84.7 MiB** versus the previous Arrow scan. The full CLI took 0.30 s longer. Compared to the row scan, input throughput rose 17.3% and peak RSS increased by 38.8 MiB. Each workload produced identical retained records and trace JSONL in every run. The runner verified that the Parquet reader cache files kept the same paths, sizes and modification times.

The direct tests passed 26 cases under both Datasets 4.7.0 and 4.8.4. The integrated suite passed 79 cases. [Session timings and fingerprints](results-standalone-minhash-bounded-links.json)

## Reproduce

The input and reader cache come from a completed run using the pinned multilingual corpus. Follow the fixture commands for the 1.5-million-row workload in the [Arrow band benchmark](STANDALONE_MINHASH_ARROW_BANDS.md#reproduce). The reader cache directory belongs to one completed arm using that exact Parquet file. Use the [previous Arrow checkout](https://github.com/apex-mochen/data-juicer/commit/5ae0fb6352b937eec6ba4bf0f546a801c756f97f), [bounded-link checkout](https://github.com/apex-mochen/data-juicer/commit/b82a3106c587a8155c95a92bd7e2a3a407eb3224), and [row-scan checkout](https://github.com/apex-mochen/data-juicer/commit/d42893cf83eee0e6ad5367d6b29252e1290e2076). All three use the same hash and trace code.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python benchmarks/document_minhash/benchmark_minhash_bounded_links.py `
  --before ../arrow --after ../bounded --row-scan ../row-scan `
  --input ./arrow-bands-stress/input.parquet `
  --reader-cache ./arrow-bands-stress/pair-0-before/reader-cache `
  --output ./bounded-links-stress --workers 2 --pairs 2 --trace-num 319
```

For the 97,032-row workload use the source-order input from the earlier benchmark, its reader-cache directory, a new output directory, and omit `--row-scan`.
