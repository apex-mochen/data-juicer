# Benchmark automatic MinHash band selection

The shared MinHash tuner searches feasible numbers of bands and rows per band. With rows per band r and band count b, substituting u = s^r into the integral of the probability of no collision gives a beta integral with shape parameters 1/r and b + 1. Its lower part gives the area needed for the false-positive loss and its upper part gives the false-negative loss. The original quadrature handles near ties, edge thresholds, and degenerate weight settings. [SciPy incomplete beta definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.betainc.html)

## Layout agreement

The full grid compares the production functions at main `3ce7b12` and candidate `156076efe0a6ab07817d98310e9585db57ef309c`. All 407 cases agreed, including the threshold boundaries, asymmetric weights, zero-weight cases and points on either side of a crossover. Warm 4,096-permutation layout selection at Jaccard threshold 0.7 took 1.429 s before and 0.038 s after, using five calls per revision. [Layout grid and timing samples](solver-results.json)

## End-to-end results

Each recipe begins from the same 512 public CC-News documents and 32 appended copies from those documents. The derived input SHA-256 is `d9ec436e5220de356bd2d800d972c36021ce3436450861ff37bfa99d13a71ec2`. Runs use a Jaccard threshold of 0.7, two workers, character-independent space tokenization and five-token shingles. Three pairs for each permutation count alternated launch order. The timer includes interpreter startup, Parquet read, layout selection, hashing, grouping, tracing, output and process exit. Windows, Python 3.12.14, Datasets 4.7.0 and SciPy 1.14.1.

| Permutations | Chosen bands × rows | CLI median seconds, before / after | Median input rows/s, before / after |
| ---: | ---: | ---: | ---: |
| 128 | 14 × 9 | 6.098 / 5.936 | 89.21 / 91.64 (+2.7%) |
| 1,024 | 73 × 14 | 7.067 / 6.784 | 76.98 / 80.19 (+4.2%) |
| 4,096 | 240 × 17 | 11.098 / 9.687 | 49.02 / 56.16 (+14.6%) |

For each configuration, all retained Parquet and trace files were byte-identical between revisions. This experiment emphasizes startup for short CPU batches. It does not estimate throughput for a continuously running Ray cluster or a large hashing-bound job. [Raw CLI timings, sampled memory and output hashes](cli-results.json)

The standalone runner passed 12 MinHash tests. On Datasets 5.1.0, 20 MinHash and permutation tests passed.

## Reproduce

Obtain the input Parquet following the [CC-News data preparation recipe](https://github.com/apex-mochen/data-juicer/tree/1d6f0902078413363f583363d8ac78cb48d3d974/benchmarks/document_minhash/quality-representative/ccnews/coverage-gate). Check out the two revisions in separate worktrees with the same installed dependencies, and use the published scripts.

```powershell
$baseline = "E:/replay/data-juicer-main"
$candidate = "E:/replay/data-juicer-candidate"
$scripts = "E:/replay/minhash-layout-artifacts"
$input = "E:/replay/scored.parquet"
$env:PYTHONPATH = $candidate
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$scripts/solver_check.py" $baseline "E:/replay/solver-results.json"
python "$scripts/replay.py" $baseline $candidate $input "E:/replay/cli-layout-runs" --pairs 3 --workers 2
```

Codex assisted with implementation and ran the benchmarks.
