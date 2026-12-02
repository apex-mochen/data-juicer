# Reuse identical documents during exact MinHash verification

In an exact-verification run, a document already present in every matching band can stand in for a byte-identical incoming text in later comparisons. The incoming row still joins the component with its own ID and score. When the first row differs across bands or its text differs, every candidate remains eligible for exact verification. Matching only part of the signature cannot take the shortcut. This also preserves the behavior of explicit precomputed signatures.

## Full recipe replay

Both revisions ran with eight CPU workers, exact Jaccard 0.7 and the minimum word-repetition score for representative selection. The reference implementation is the [verified pipeline at e103995](https://github.com/apex-mochen/data-juicer/tree/e1039959beae5c051f9f2a64c47806b01142567f/benchmarks/document_minhash/quality-representative/ccnews/verified-pipeline). The first workload is its original scored Parquet. The stress workload appends 1,024 copies of each of 24 seeded CC-News articles, assigning unique row numbers while keeping source scores. Each workload ran three alternating-order pairs on Windows with Python 3.12.14. Measurements cover fresh Python process startup through Parquet export and exit, with Jaccard verification enabled in both arms.

| Input | Rows | Median session seconds, before / after | Median rows/s, before / after | Sampled peak tree RSS in MiB, before / after |
| --- | ---: | ---: | ---: | ---: |
| Original CC-News | 65,536 | 35.97 / 34.88 | 1,821.82 / 1,878.78 (+3.1%) | 2,540 / 2,502 |
| CC-News with repeated articles | 90,112 | 54.34 / 48.27 | 1,658.15 / 1,866.77 (+12.6%) | 2,812 / 2,740 |

All paired runs produced byte-identical Parquet within each workload. Both workloads kept the same 55,629 ordered row IDs as the independent reference. The optimization reused a candidate for 5,834 rows on the original corpus and 28,362 on the stress corpus. The third natural-corpus pair had less than 0.1% throughput difference. The replicated workload measures sensitivity to repeated documents. [Raw per-run results and hashes](results.json)

The repository's standalone runner passed 22 MinHash cases. The new regression checks representative scores, unrelated text with identical precomputed bands, and future collision edges that require a different band.

## Reproduce

Check out e103995 and this commit as separate worktrees, prepare the scored input following the verified pipeline instructions, and run the following commands with Data-Juicer installed.

```powershell
$baseline = "E:/replay/minhash-verified-base"
$optimized = "E:/replay/minhash-verified-repeats"
$branchArtifacts = "$optimized/benchmarks/document_minhash/quality-representative/ccnews/repeated-verification"
$reference = "$baseline/benchmarks/document_minhash/quality-representative/ccnews/verified-pipeline/reference.json"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$branchArtifacts/replay_repeated.py" $baseline $optimized "E:/replay/scored.parquet" "E:/replay/minhash-repeated-runs" --reference $reference
```

Codex implemented and ran the prototype and validation.
