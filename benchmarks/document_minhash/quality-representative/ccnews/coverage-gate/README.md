# Exact Jaccard checks for score-based MinHash representatives

This offline replay uses the 65,536 CC-News articles and the same built-in word repetition score as the [minimum-score recipe](../repetition-score/README.md). It computes signatures with Data-Juicer at `c90213e` and groups records using the same band tables and minimum-root union-find. All policies use this fixed grouping. The scorer, read, and MinHash grouping are shared before timing representative selection and export.

## Selection rules

- Earliest keeps the original representative of each component.
- Minimum score prefers the lowest word repetition ratio, with input order as the tie-breaker.
- Anchor guard prefers a better-scoring candidate when it reaches the chosen exact Jaccard floor against the original representative.
- Coverage guard prefers a better-scoring candidate when it reaches that floor against every member already covered by the original representative. Coverage includes the original representative itself. Each group falls back to the original record when there is no qualifying candidate.

The exact score is Jaccard over sets of five casefolded Unicode words. This is an extra content-overlap test independent of the approximate band collisions.

## Results

All policies kept one record for each of the 54,643 components. Replaying the two unguarded policies reproduced the original recipe's selected row IDs and the repetition score of each retained row. The guard arms each produced repeatable Parquet output across all three cycles.

| Policy | Representative changes | Newly below Jaccard 0.7 | Newly below Jaccard 0.8 | Mean word repetition | Median selection + export |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earliest | 0 | 0 | 0 | 2.00199% | 0.460 s |
| Minimum score | 550 | 206 | 449 | 1.98516% | 0.514 s |
| Anchor guard at 0.7 | 485 | 30 | 303 | 1.99039% | 0.956 s |
| Coverage guard at 0.7 | 471 | 0 | 268 | 1.99124% | 1.293 s |
| Anchor guard at 0.8 | 400 | 19 | 86 | 1.99463% | 0.876 s |
| Coverage guard at 0.8 | 389 | 12 | 0 | 1.99510% | 1.501 s |

"Newly below" counts members that met the stated floor with the earliest representative and fall below it with the new representative. The new representative is excluded because it is kept. At a floor of 0.7, the coverage guard used 3,626 exact checks and added 0.779 s to the median selection-and-export stage relative to minimum score. At 0.8 it used 10,944 checks and added 0.987 s. The shared scored-Parquet read and MinHash build took 21.154 seconds on the eight-worker Windows host. These measurements test changes in overlap and repetition, without ground-truth duplicate labels or claims about model quality. [Per-cycle timings and all threshold counts](results.json)

## Reproduce

Run the [minimum-score recipe](../repetition-score/README.md) first to produce the input and reference exports. Redirect all output paths to a clean working directory. Then use the following PowerShell commands from the same Data-Juicer checkout.

```powershell
$root = (Get-Location).Path
$scripts = "E:/replay/benchmarks/document_minhash/quality-representative/ccnews/coverage-gate"
$previous = "E:/ccnews-min-replay/run"
$work = "E:/ccnews-coverage-gate"
New-Item -ItemType Directory -Force $work | Out-Null
$score = @{
    project_name = "minhash-repetition-score-foundation"
    dataset = @{ configs = @(@{ type = "local"; path = "$previous/input.parquet" }) }
    export_path = "$work/scored.parquet"
    export_type = "parquet"
    keep_stats_in_res_ds = $true
    np = 8
    work_dir = "$work/score-op"
    use_cache = $false
    open_tracer = $false
    process = @(@{ word_repetition_filter = @{ rep_len = 5; min_ratio = 0.0; max_ratio = 1.0 } })
}
$score | ConvertTo-Json -Depth 7 | Set-Content -Encoding utf8 "$work/score-recipe.json"
$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python tools/process_data.py --config "$work/score-recipe.json"
python "$scripts/replay.py" "$work/scored.parquet" "$previous/baseline/output.parquet" "$previous/1-cluster_min/output.parquet" "$work/replay" --workers 8 --cycles 3
```

Scored Parquet SHA-256 `639ea2d96628256e87edeecc42faf37b235df9b5539e18b819a641e9e95f8f60`. Codex executed the corpus scoring, comparison, and output checks.

[Exact-check optimization and duplicate-heavy replay](optimization.md)
