# Windowed dictionary encoding for dense standalone MinHash bands

The Arrow collision scan can project a large band in windows of 393,216 rows. It keeps the encoded indices and compact dictionaries from those windows, then reconciles the dictionaries before finding first matches. The scan uses this path when the input covers at least two windows and the first band has at most half as many distinct values as rows in the first window. Smaller inputs and high-cardinality samples use the single encoding pass. Null band values remain one distinct matching group after reconciliation. [Arrow dictionary unification](https://arrow.apache.org/docs/python/generated/pyarrow.ChunkedArray.html#pyarrow.ChunkedArray.unify_dictionaries)

## End-to-end comparison

Each workload ran two alternating groups under the standard standalone UID recipe. All arms used two workers, the same prepared Parquet file and pre-populated reader cache, disabled operator caching, and a trace budget of 319. For the large workload, 50,000 texts were repeated in 30 separated sweeps. The smaller workload used 97,032 original multilingual records.

| Workload | Scan | Full CLI (s) | Collision scan (s) | Collision peak RSS (MiB) | Whole-job peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,500,000 rows | Row scan | 41.436 | 10.509 | 2,350.0 | 2,350.0 |
| 1,500,000 rows | Previous Arrow scan | 34.576 | 4.035 | 2,388.1 | 2,388.3 |
| 1,500,000 rows | Windowed Arrow encoding | 34.925 | 4.381 | 2,327.0 | 2,335.1 |
| 97,032 original rows | Previous Arrow scan | 15.018 | 0.238 | 538.8 | 921.7 |
| 97,032 original rows | Windowed candidate, single pass selected | 15.168 | 0.246 | 539.2 | 921.6 |

The table reports medians. The full CLI includes startup through process exit. The windowed scan lowered whole-job peak RSS by 53.2 MiB relative to the previous Arrow scan and increased median wall time by 0.35 s on the dense workload. Compared with the row scan, the same two groups achieved 18.7% higher throughput and 14.9 MiB lower peak RSS.

The run logs confirmed that only the windowed candidate on the dense workload selected windowed encoding. All ten sessions matched retained records, trace JSONL, and cluster counts within their workload. The Parquet reader cache paths, sizes, and modification times were unchanged. Direct tests passed 27 cases on Datasets 4.7.0 and 4.8.4. The integrated suite passed 80 cases. [Session measurements and output checksums](results-standalone-minhash-windowed-bands.json)

## Reproduce

Use the pinned multilingual corpus and prepared reader caches from the [Arrow band benchmark](STANDALONE_MINHASH_ARROW_BANDS.md#reproduce). The runs used Windows 11, Python 3.12.14, Datasets 4.8.4, PyArrow 26.0.1, NumPy 2.2.6, and psutil 7.2.2. Check out the [row scan](https://github.com/apex-mochen/data-juicer/commit/d42893cf83eee0e6ad5367d6b29252e1290e2076), [bounded links baseline](https://github.com/apex-mochen/data-juicer/commit/b82a3106c587a8155c95a92bd7e2a3a407eb3224), and [windowed candidate](https://github.com/apex-mochen/data-juicer/commit/41b8e19666bd1b470c4998df76fad196174ab7b8). All three use the same hash and trace code.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python benchmarks/document_minhash/benchmark_minhash_bounded_links.py `
  --before ../bounded-links --after ../windowed --row-scan ../row-scan `
  --input ./arrow-bands-stress/input.parquet `
  --reader-cache ./arrow-bands-stress/pair-0-before/reader-cache `
  --output ./windowed-bands-stress --workers 2 --pairs 2 --trace-num 319
```

For the original 97,032 rows, change the input and reader cache to the source-order workload, use a fresh output directory, and omit `--row-scan`.
