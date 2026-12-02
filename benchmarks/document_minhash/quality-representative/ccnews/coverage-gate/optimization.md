# Scaling exact representative checks in duplicate-heavy components

The reference in `replay.py` checks the overlap of each promising candidate with every original component member that the earliest representative covers. The optimized comparison reuses one shingle set per exact text in that component. Candidate rows still keep their own scores and identities. The comparison rejects a pair whenever the smaller set size divided by the larger set size is below the floor, then computes one exact intersection for the remaining pairs.

Two workloads use the scored [65,536-article CC-News fixture](README.md). The natural workload uses the original rows. The stress workload takes the same components and expands every member of 550 mixed-text, score-changing components to eight exact copies, including the original. This gives 82,077 rows, with the same component membership by construction. Copies keep the source row's score and metadata. This controls repetition independently of the corpus or clustering policy.

## Results

| Input workload | Jaccard floor | Exact set intersections, reference → optimized | Median selection + export, reference → optimized |
| --- | ---: | ---: | ---: |
| 65,536 natural rows | 0.7 | 3,626 → 2,397 | 1.285 → 1.196 s |
| 65,536 natural rows | 0.8 | 10,944 → 2,065 | 1.524 → 1.146 s |
| 82,077 stressed rows | 0.7 | 47,131 → 2,397 | 7.703 → 1.152 s |
| 82,077 stressed rows | 0.8 | 531,485 → 2,065 | 20.674 → 1.007 s |

Each workload and floor ran three paired cycles. Both implementations chose the same positions in every run and wrote the same bytes for all 54,643 retained records. For a given floor, the natural and stress outputs were also byte-identical. The timing excludes shared input reading and MinHash clustering, which took 20.775 seconds for the natural data. It includes both representative selection and writing its Parquet output. The measurement covers the selection and export stage of the offline guard on fixed components. [Raw measurements](optimized-results.json)

The seeded check covers 640 comparisons of the full representative policy and 980 exact predicate cases, including empty sets and threshold equality. Both the benchmark and the small check cover ties and distinct scores on identical text.

## Reproduce

Generate the scored Parquet using the [original coverage replay](README.md). Run the following from the feature checkout at `c90213e` with the same dependencies.

```powershell
$root = (Get-Location).Path
$scripts = "E:/replay/benchmarks/document_minhash/quality-representative/ccnews/coverage-gate"
$work = "E:/ccnews-coverage-gate"
$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$scripts/check_optimized.py"
python "$scripts/compare_optimized.py" "$work/scored.parquet" "$work/optimized-replay" --workers 8 --pairs 3 --stress-copies 8
```

Codex executed the corpus replay and the equivalence checks.
