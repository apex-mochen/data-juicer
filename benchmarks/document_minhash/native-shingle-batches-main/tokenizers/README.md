# Word tokenizers with native MinHash shingle batching

This replay compares [#1330](https://github.com/datajuicer/data-juicer/pull/1330) at `91d6985` and its base `00191e7`. Both worktrees use identical native binaries. The input reuses the two prepared 128-row shards of the original 65,536-character FineWeb workload. Each shard contains one copy of each document. The replay preserves the original records and their order.

Punctuation and whitespace tokenization use five-token shingles, 64 permutations and an explicit 8 × 8 layout. On Windows with Ray 2.51.0, each tokenizer ran three alternating pairs on fresh clusters with four CPU slots. Actual hash actors received two 128-row batches per session. Peak working set is the largest lifetime peak measured at the end of a hash batch. The session clock includes Ray startup, the recipe through Parquet export, and shutdown. Input preparation and verification are outside this clock.

| Tokenizer | Median actor peak MiB, base → candidate | Median input rows/s, base → candidate |
| --- | ---: | ---: |
| Punctuation | 395.52 → 307.89 (−22.1%) | 23.29 → 23.25 |
| Whitespace | 483.46 → 305.93 (−36.7%) | 23.17 → 22.72 |

For each tokenizer, all six exported datasets had the same 128 records, with matching fields and read order. In an isolated hash call per arm, the full 1,024 band records matched. The isolated process peaks were 376.88 → 288.46 MiB with punctuation tokenization and 464.86 → 286.72 MiB with whitespace tokenization.

The paired results use Ray 2.51.0 and a short temporary path. Two exploratory Ray 2.52.0 runs stopped during cluster startup, before hashing, and are excluded. The workload uses English web text and a single machine.

## Reproduce

Use two source trees at the specified revisions with matching compiled native extensions, Ray 2.51.0, Python 3.12.14, and PyArrow 26.0.1. The original [65,536-character workload](../README.md) generates the two shards. Give the runner a short writable Ray temp directory on Windows.

```powershell
$env:DJ_BENCH_RAY_TEMP = 'E:/replay/raytmp'
New-Item -ItemType Directory -Force $env:DJ_BENCH_RAY_TEMP | Out-Null
$env:TEMP = $env:DJ_BENCH_RAY_TEMP
$env:TMP = $env:TEMP
$env:RAY_USAGE_STATS_ENABLED = '0'
python ./measure.py E:/replay/data-juicer.git E:/replay/before E:/replay/after E:/replay/full2-long-1-before/inputs E:/replay/tokenizers
```

[Per-run measurements, fixture hashes, and output digests](results.json). Codex executed the local benchmark.
