# Exact document hashing after a metadata filter

The standalone exact deduplicator projects the text column from eligible indexed views. It hashes rows in logical order, writes hash-only Arrow shards, and attaches the hashes to the backing table while keeping its payload buffers and row index. The existing row mapper handles very sparse views, selected null texts, custom formats, precomputed hashes, and compressed caches.

The fixture repeats each of 4,096 distinct texts from the pinned multilingual corpus three times. The built-in `specified_field_filter` discards the middle copy by metadata, leaving an indexed view of 8,192 rows. The exact deduplicator then retains 4,096 rows. An explicit source position distinguishes the copies.

```powershell
python benchmarks/document_minhash/benchmark_filtered_exact_document.py `
  --before ../before --after ../after --source ./multilingual.parquet `
  --output ./filtered-exact --documents 4096 --widths 256 4096 --workers 2 --pairs 3
```

The Windows comparison holds operator work directories fixed, populates filter caches for both checkouts, and alternates fresh CLI jobs. Each measured pair rebuilds only the exact hash shards and then replays with the hash shards populated. The harness checks shard schemas, paths and modification times, the expected retained row positions, retained data, the stats side file, and 319 exact traces. Tracing is enabled for exact deduplication. An initial all-operator trace on Windows failed in a filter worker with a multiprocessing authentication error, so the timed runs use the exact operator's trace only.

| Text passthrough payload | Median fresh hash CLI | Median warm hash CLI | Fresh hash peak RSS | Two hash shards |
| --- | ---: | ---: | ---: | ---: |
| 256 B per row | 8.966 → 8.378 s | 4.683 → 4.716 s | 1,240.2 → 1,086.0 MiB | 9.37 → 0.28 MiB |
| 4 KiB per row | 9.562 → 6.981 s | 5.137 → 4.827 s | 1,416.6 → 1,216.7 MiB | 39.37 → 0.28 MiB |

The 4 KiB fixture improved median end-to-end throughput by 37.0% when rebuilding the exact hash cache. The two hash shards occupied 41,280,416 bytes before the change and 297,232 bytes afterward. On 256 B rows, the warm end-to-end median increased by 33 ms. In each workload, the final rows, stats, and 319 traces matched byte for byte. All warm exact replays reused their hash shards. Larger fixture attempts failed locally because of temporary storage exhaustion or a Windows filter worker exiting before exact deduplication, so the published paired measurement uses 12,288 input rows.

[Per-run timings, cache schemas, and output checksums](results-filtered-exact-document.json)

## Compatibility with MinHash

The available combined heads also ran the filter → exact → MinHash pipeline with 12,288 input rows and a 2 KiB payload. Both revisions exported the same 4,083 records, stats, 319 exact traces, and 13 MinHash traces. This replay is a correctness check.

```powershell
python benchmarks/document_minhash/benchmark_filtered_exact_document.py `
  --before ../combined-before --after ../combined-after --source ./multilingual.parquet `
  --output ./filtered-exact-integrated --documents 4096 --widths 2048 --verify-minhash
```

[Combined CLI measurements and output checksums](results-filtered-exact-integrated.json)

## Reuse indexed hashes across two oversampling seeds

The standalone pipeline uses the built-in random selector to sample 24,576 logical rows
from 16,384 physical rows. Both seeds select a full cycle and then repeat half of it in
different order. The source is the pinned QQP, GSM8K, and Chinese PAWS-X mixture.
Each input row has a 4 KiB payload, and the fixture repeats its text eight times.

The control `881e8c96` and candidate `1cd7d74f` both use the projected text path.
The CLI can sort the format's full column list during sampling even when the Arrow column
order stays fixed. Both checkouts accept that complete Python-format list and preserve
the formatted output columns. The original PR head used the row mapper for this input.
The candidate additionally hashes each selected physical row once and gives the same
physical selection the same projected cache identity across seeds.

Three alternating pairs use two CPU workers and a trace limit of 319. A cold run uses seed
17 and a fresh cache. A reseeded run uses seed 47 and the first run's cache. The CLI
timings include load, sampling, deduplication, tracing, and export.

| Session | Control median | Candidate median | Throughput change | Exact op median | Peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold | 6.545 s | 6.374 s | +2.7% | 2.000 → 1.893 s | 1068.9 → 1019.0 MiB |
| reseeded | 6.274 s | 4.684 s | +33.9% | 1.950 → 0.111 s | 919.1 → 466.3 MiB |

Both checkouts wrote two hash-only Arrow shards for seed 17. Every control replay wrote
two more shards. Every candidate replay reused the first two paths and modification
times. The retained row positions independently matched each seed's order. All exports
and 319 trace records matched the original PR head byte for byte within each seed.
Ten focused tests passed, including a different physical subset that builds a new cache.

```bash
python benchmarks/document_minhash/benchmark_reshuffled_exact_document.py \
  --before ../format-control --after ../physical-hashes --source ./multilingual.parquet \
  --output ./exact-reshuffle --workers 2 --pairs 3
```

[Per-run timings, export checksums, and hash shard manifests](results-exact-document-reshuffled.json)
