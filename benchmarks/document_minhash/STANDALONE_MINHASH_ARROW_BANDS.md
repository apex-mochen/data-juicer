# Arrow band scanning for standalone MinHash

The prior scan reads all band signatures through Python and holds a lookup table for each band. The candidate dictionary-encodes one band at a time in Arrow, merges the encoded indexes across chunks, and links each duplicate to the first row with the same band value. Band order can change the order of joins. Each connected component still retains the smallest row index or UID. [Arrow dictionary encoding](https://arrow.apache.org/docs/python/generated/pyarrow.compute.dictionary_encode.html)

The Arrow path uses full-width binary signatures in the default physical Arrow layout. It starts at 10,000 rows and requires an average of at least 32 rows per Arrow chunk. Indexed rows, custom or projected formats, fragmented chunks, and irregular signature lists continue through the Python scan. The band dictionary uses wider offsets when the input band can exceed the binary offset limit.

## End-to-end results

Both arms use the same hash and trace code from [#1283](https://github.com/datajuicer/data-juicer/pull/1283) and [#1309](https://github.com/datajuicer/data-juicer/pull/1309). They run the normal standalone CLI with two workers, a fresh Parquet reader cache, operator caching disabled, and a trace budget of 319. The benchmark uses the pinned QQP, GSM8K, and Chinese PAWS-X corpus. The stress workload preserves the order of each sweep of the same 50,000 distinct texts across 30 sweeps.

| Workload | A/B pairs | Full CLI time | Collision scan | Collision peak RSS | Full-process-tree peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 97,032 original rows, compact codes | 2 | 15.630 → 15.810 s | 0.424 → 0.251 s | 732.0 → 573.7 MiB | 943.1 → 944.0 MiB |
| 1,500,000 separated copies, compact codes | 1 | 41.400 → 37.142 s | 10.537 → 4.095 s | 2,379.2 → 2,491.6 MiB | 2,379.2 → 2,491.6 MiB |
| 97,032 original rows, final format guard | 1 | 15.525 → 15.786 s | 0.437 → 0.246 s | 716.3 → 573.9 MiB | 943.9 → 943.9 MiB |

Two-pair figures are medians. The 1.5-million-row comparison measures a single pair on the compact-code revision. Throughput increased from 36,232 to 40,385 input rows/s and peak RSS rose by 112.4 MiB. The final release candidate adds a projected-format guard to the compact-code revision. The guarded candidate repeated the natural workload in the third row. RSS is sampled across the process tree. The collision peak uses samples between the start and completion messages for the scan.

The ungated prototype took 1.615 → 3.128 seconds in the collision phase on ordinary 97,032-row scalar hashing. A paired replay with the layout gate used the Python scan in both arms and took 1.726 → 1.678 s during clustering. The earlier Arrow prototype also copied the band's binary payloads before encoding. Combining dictionary indexes after encoding lowered the observed stress-case peak from 2,582.8 MiB in the initial two-pair comparison to 2,491.6 MiB in the compact-code pair.

All 22 CLI sessions matched retained and trace bytes within their workload. The logs agreed on 6,892 duplicate clusters in the 97,032-row experiments and 46,952 in the 1.5-million-row experiments. Logs also confirmed which scan ran. The direct candidate passed 25 tests and eight subtests on each of Datasets 4.7.0 and 4.8.4. The final integrated candidate passed 78 tests and 18 subtests. Tests cover transitive collisions across chunks, unsigned UIDs, null band keys, projected formats, ragged signatures, fragmented input, and widened offsets.

## Reproduce

Use the original corpus prepared from the files pinned in [input preparation](README.md#prepare-inputs). Both checkouts use Windows, Python 3.12.14, Datasets 4.8.4, NumPy 2.2.6, PyArrow 26.0.1, and psutil 7.2.2. Check out [integrated control](https://github.com/apex-mochen/data-juicer/commit/d42893cf83eee0e6ad5367d6b29252e1290e2076) and [compact-code candidate](https://github.com/apex-mochen/data-juicer/commit/bb67ed1236c96e3235b488fa9a569c212db13000) separately.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../control --after ../candidate --source ./multilingual.parquet `
  --output ./arrow-bands-natural --documents 97032 --copies 1 --order source `
  --with-uid --workers 2 --pairs 2 --trace-num 319 --fresh-reader-cache
```

For the stress workload use a fresh output directory, `--documents 50000 --copies 30 --order separated --pairs 1`. For the final format-guard pair use [the integrated release candidate](https://github.com/apex-mochen/data-juicer/commit/5ae0fb6352b937eec6ba4bf0f546a801c756f97f) and `--pairs 1` with the other natural-workload settings. [Per-run data, checksums, scan selection, and exact revisions](results-standalone-minhash-arrow-band-scan.json)
