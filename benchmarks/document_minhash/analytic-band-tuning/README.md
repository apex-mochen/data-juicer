# Benchmark automatic MinHash band selection

The shared MinHash tuner searches feasible numbers of bands and rows per band. With rows per band r and band count b, substituting u = s^r into the integral of the probability of no collision gives a beta integral with shape parameters 1/r and b + 1. Its lower part gives the area needed for the false-positive loss and its upper part gives the false-negative loss. The original quadrature handles near ties, edge thresholds, and degenerate weight settings. [SciPy incomplete beta definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.betainc.html)

## Layout agreement

The full grid compares the production functions at main `3ce7b12` and candidate `156076efe0a6ab07817d98310e9585db57ef309c`. All 407 cases agreed, including the threshold boundaries, asymmetric weights, zero-weight cases and points on either side of a crossover. Warm 4,096-permutation layout selection at Jaccard threshold 0.7 took 1.429 s before and 0.038 s after, using five calls per revision. [Layout grid and timing samples](solver-results.json)

## End-to-end results

Each recipe begins from the same 512 public CC-News documents and 32 appended copies from those documents. The derived input SHA-256 is `d9ec436e5220de356bd2d800d972c36021ce3436450861ff37bfa99d13a71ec2`. Runs use a Jaccard threshold of 0.7, two workers, space tokenization and five-token shingles. Three pairs for each permutation count alternated launch order. The timer includes interpreter startup, Parquet read, layout selection, hashing, grouping, tracing, output and process exit. Windows, Python 3.12.14, Datasets 4.7.0 and SciPy 1.14.1.

| Permutations | Chosen bands × rows | CLI median seconds, before / after | Median input rows/s, before / after |
| ---: | ---: | ---: | ---: |
| 128 | 14 × 9 | 6.098 / 5.936 | 89.21 / 91.64 (+2.7%) |
| 1,024 | 73 × 14 | 7.067 / 6.784 | 76.98 / 80.19 (+4.2%) |
| 4,096 | 240 × 17 | 11.098 / 9.687 | 49.02 / 56.16 (+14.6%) |

For each configuration, all retained Parquet and trace files were byte-identical between revisions. The throughput figures apply to short CPU batches that start a new Python process for each recipe. [Raw CLI timings, sampled memory and output hashes](cli-results.json)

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
## Crossover regression

This follow-up locates 804 numerical crossovers between LSH layouts for 16, 64, and 256 permutations and three positive FP/FN weight splits. It scans thresholds from 0.08 to 0.97 and refines intervals where the analytical winner changes. Each crossover was tested at the computed point and at offsets of ±1e-9 and ±5e-6. The two production solver functions were loaded from the same frozen base and PR commits used above. All 4,020 comparisons picked the same layout. The candidate used the quadrature fallback in 2,668 of these deliberately boundary-heavy cases. The crossover search samples the specified threshold interval.

| Permutations | Threshold | Chosen layout in both arms | Retained rows |
| ---: | ---: | ---: | ---: |
| 64 | 0.6924393343934867 | 9 × 7 | 481 |
| 64 | 0.6924393363934866 | 8 × 8 | 481 |
| 256 | 0.7007041262203297 | 25 × 10 | 481 |
| 256 | 0.7007041282203297 | 23 × 11 | 483 |

For those four configurations, eight full CLI runs processed the same 544-row CC-News input used above. The corresponding Parquet and trace files matched byte for byte. At 256 permutations, crossing the threshold changes the retained rows. This is a compatibility check for borderline recipes. Timings from these individual runs are descriptive.

Use the same environment and worktrees as above. Run the original CLI replay once to generate its `prepared.parquet`, then replay the crossovers:

```powershell
python "$scripts/verify_crossovers.py" $candidate "E:/replay/crossover-results.json"
python "$scripts/replay_crossovers.py" "E:/replay/crossover-results.json" $baseline $candidate "E:/replay/cli-layout-runs/prepared.parquet" "E:/replay/crossover-cli"
```

[Full crossover comparisons](crossover-results.json) and [CLI output receipts](crossover-cli-results.json).

## Native Ray integration

The native Ray operator also calls the automatic layout tuner. On Windows with Ray 2.51.0, four complete CLI recipes used the same 544 CC-News rows, 256 permutations, the same native binary, and four local CPU slots. The recipe explicitly retained the statistics column so that the comparison covered existing document metadata. The driver recorded each layout returned by the tuner during the normal operator initialization.

| Threshold | Observed layout in both revisions | Retained records in both revisions |
| ---: | ---: | ---: |
| 0.7007041262203297 | 25 × 10 | 482 |
| 0.7007041282203297 | 23 × 11 | 482 |

The native Ray exports matched across the base and candidate in content, retained IDs, and read order. The retained IDs also agreed across the two layouts on this fixture. This validates the native path independently of the standalone pipeline. The four timings are descriptive.

Install Ray 2.51.0 and build or install the matching native extension in both worktrees, then pass the same prepared Parquet from the earlier replay:

```powershell
python "$scripts/replay_native.py" $baseline $candidate "E:/replay/cli-layout-runs/prepared.parquet" "E:/replay/native-crossover"
```

[Native Ray output receipts](native-ray-crossover-results.json).

## Native Ray cold-start timing

Four alternating pairs ran independent Python processes and local Ray 2.51.0 clusters on Windows. Each recipe used the same 544 CC-News rows, four CPU slots, matching native extension binaries, 4,096 permutations, and Jaccard threshold 0.7. The driver timed the actual automatic layout call. The recipe timer covers the complete Data-Juicer entry point after Ray starts, including the Parquet export. The process timer also includes interpreter and Ray startup, output verification, and shutdown.

| Median seconds | Base | Candidate |
| --- | ---: | ---: |
| Layout selection call | 1.566 | 0.101 |
| Recipe after Ray startup | 9.015 | 7.696 |
| Full process | 14.787 | 13.654 |

All four pairs improved full-process time. All eight runs selected 240 × 17 and retained the same 481 rows in the same read order, including the original metadata. Measurements apply to fresh local processes on this short batch at 4,096 permutations.

Use the same environment and prepared Parquet as in the native crossover replay:

```powershell
python "$scripts/perf_native.py" $baseline $candidate "E:/replay/cli-layout-runs/prepared.parquet" "E:/replay/native-startup" --pairs 4
```

[Raw layout, recipe, and full-process timings](native-ray-startup-results.json).
