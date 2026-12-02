# Project nested MinHash scores before Python decoding

This experiment follows Data-Juicer [#1331](https://github.com/datajuicer/data-juicer/pull/1331). Standalone MinHash reads the numeric score leaf from the Arrow struct in bounded batches. The decoded scores follow the dataset's logical row order. A null parent still yields a null score. The existing column reads remain available for flat scores, custom formats and dataset subclasses.

## Whole CLI replay

Both arms ran the same 65,536 scored CC-News articles under Datasets 4.7.0, with eight CPU workers, 256 permutations, 32 bands, a five-word shingle and the minimum word-repetition score for representative selection. The wide input adds a synthetic sibling containing 64 numeric values per row. It leaves the document and ranking score unchanged. Each workload ran three alternating A/B pairs. The clock includes startup, input read, MinHash, tracing, export and exit.

| Input | CLI median rows/s, before / after | Median MinHash seconds, before / after | Aggregate peak RSS median MiB, before / after |
| --- | ---: | ---: | ---: |
| Original CC-News | 1,866.91 / 1,899.14 (+1.7%) | 27.043 / 26.294 | 2,729 / 2,728 |
| CC-News with 64 additional values per row | 1,583.56 / 1,588.45 (+0.3%) | 31.129 / 30.684 | 2,751 / 2,834 |

One pair regressed in each workload. Whole-job RSS did not consistently decrease, and the CLI timings do not establish a stable throughput improvement.

Every paired output Parquet and duplicate trace was byte-identical within its workload. All runs selected the same 54,643 row IDs in input order, and each trace file contained 256 duplicate decisions. [Raw full CLI results](results.json)

## Score decoding

These timings measure score extraction from an already loaded NestedDataset. Seven alternating decode pairs verify equal values. A separate tracemalloc pass measures peak Python allocations in each arm. A CLI smoke test separately confirmed that the standard recipe reached the Arrow projection.

| Input | Median decode ms, before / after | Peak Python allocation MiB, before / after |
| --- | ---: | ---: |
| Original CC-News | 70.70 / 3.60 | 5.64 / 2.09 |
| CC-News with 64 additional values per row | 227.89 / 4.62 | 25.71 / 2.10 |

[Raw score decoding results](decode.json)

The official standalone suite passed 18 MinHash cases. Tests cover a nested score under a null parent and an indexed dataset using unsigned integers above the exact float64 range. The same 18 tests passed under Datasets 5.1.0.

## Reproduce

Use the original scored Parquet from the [CC-News recipe](https://github.com/apex-mochen/data-juicer/tree/1d6f0902078413363f583363d8ac78cb48d3d974/benchmarks/document_minhash/quality-representative/ccnews/coverage-gate). Check out the recorded baseline and candidate revisions as separate worktrees. Set Python's import path to the candidate worktree when running the isolated score measurement.

```powershell
$base = "E:/replay/minhash-score-base"
$candidate = "E:/replay/minhash-score-projected"
$artifact = "E:/replay/score-read-artifacts"
$input = "E:/replay/scored.parquet"
$work = "E:/replay/score-read"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$artifact/replay.py" $base $candidate $input "$work" --workers 8 --pairs 3
$env:PYTHONPATH = $candidate
python "$artifact/profile_decode.py" $input "$work/wide.parquet" "$work/score-profile"
```

Baseline was `c90213e`. Candidate was `1ff9346d8dacec1c195a09d076361b2a9a39579d`. Codex implemented and ran the evaluation.
