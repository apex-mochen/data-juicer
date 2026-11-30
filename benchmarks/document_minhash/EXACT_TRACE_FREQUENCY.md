# Duplicate trace frequency counts through the standalone CLI

[Data-Juicer #1239](https://github.com/datajuicer/data-juicer/pull/1239) replaces the sets of row IDs retained for trace ranking with per-hash frequencies. The default CLI comparison keeps [the projected exact hashing from #1313](https://github.com/datajuicer/data-juicer/pull/1313) in both arms. The [control](https://github.com/apex-mochen/data-juicer/commit/0d32a9912fe563c254562fdbce1dfa71e11a718a) runs the existing trace grouping. The [integration checkout](https://github.com/apex-mochen/data-juicer/commit/518ac68842f492b6ec26f487fbf7f31bd6156844) adds #1239. Its exact hashing, cache keys and export behavior otherwise use the same code.

## Document workflow

The two variants used Windows, Python 3.12.14, Datasets 4.8.4, PyArrow 26.0.1 and two CPU workers. Both used the pinned QQP, GSM8K and Chinese PAWS-X Parquet mixture and a trace budget of 319. The original workload uses all 97,032 source rows. The repeated workload uses the first 50,000 distinct nonempty texts in 20 separated copies, for 1,000,000 input rows. Each workload ran three alternating pairs, with a first session and a separate second session per arm. The second sessions reused the original Arrow hash files, verified by their sizes, paths and modification times.

| Input and cache | Median CLI time | Median input rows/s | Median processing and tracing | Median peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 97,032 rows, cold | 6.347 → 6.274 s | 15,287 → 15,467 | 1.900 → 1.855 s | 899 → 902 MiB |
| 97,032 rows, warm | 4.540 → 5.053 s | 21,373 → 19,204 | 0.202 → 0.121 s | 414 → 388 MiB |
| 1,000,000 repeated rows, cold | 7.434 → 6.906 s | 134,509 → 144,795 | 2.888 → 2.679 s | 1,094 → 1,101 MiB |
| 1,000,000 repeated rows, warm | 4.413 → 4.300 s | 226,605 → 232,567 | 0.448 → 0.260 s | 655 → 495 MiB |

The largest peak reduction was 24.5% on the warm million-row workload. The cold peaks were close on both workloads, and the smaller warm workload took 0.513 s longer end to end despite spending less time in the logged processing phase. The full session includes startup, loading, processing, trace output and final export. The processing phase starts after load and ends at final export.

The retained and trace JSONL files were byte-identical within each workload across all 24 sessions. The source workload retained 94,563 rows and the repeated workload retained 50,000. Each produced 319 trace records. All runs used a fixed Python hash seed for the existing trace group output ordering.

```powershell
python benchmarks/document_minhash/benchmark_exact_document.py `
  --before ../exact-projected --after ../exact-projected-and-trace-counts `
  --source ./multilingual.parquet --output ./trace-counts-source `
  --documents 97032 --workers 2 --pairs 3 --warm
python benchmarks/document_minhash/benchmark_exact_document.py `
  --before ../exact-projected --after ../exact-projected-and-trace-counts `
  --source ./multilingual.parquet --output ./trace-counts-repeat `
  --documents 50000 --copies 20 --order separated --workers 2 --pairs 3 --warm
```

The checkout combining #1239 with the current main passed the three existing trace regression tests in the standalone runner. The trace and document suites passed seven tests on Datasets 4.7.0. The checkout combining #1239 with #1313 passed 11 focused tests on Datasets 4.8.4.

## Real video packet hashing

A separate check compared current main with the [current-main checkout of #1239](https://github.com/apex-mochen/data-juicer/commit/44219e27690c1fadef682110f6bf0264f7698037). It generates three short MPEG-4 clips and processes a twelve-record Parquet fixture with the standard video deduplicator. The fixture covers repeated clips, repeated clips with different captions, and empty video lists. PyAV 13.1.0 opens the media and the operator hashes the actual video packets.

With video-only matching, both revisions kept five records and emitted three duplicate traces. With video-and-text matching, both kept six records and emitted five traces. Retained rows, their order and the trace files matched byte for byte in both modes.

```powershell
python -m pip install --target ./pyav-13.1 av==13.1.0
$env:PYTHONPATH = (Resolve-Path ./pyav-13.1).Path
python benchmarks/document_minhash/verify_video_trace_frequency.py `
  --before ../data-juicer-main --after ../data-juicer-trace-counts `
  --pyav-path ./pyav-13.1 --output ./trace-counts-video
```

[Per-session timings, output checksums, cache manifests, and retained video IDs](results-exact-trace-frequency.json)
