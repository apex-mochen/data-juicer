# MinHash representative selection on CC-News

This experiment uses 32,768 articles with at least 64 Unicode word tokens from the first shard of [CC-News](https://huggingface.co/datasets/vblagoje/cc_news) at revision `81eb2ce`. The ranking score is the fraction of distinct five-word shingles within a document. It is a repetition heuristic and does not label factual accuracy or editorial quality. The articles and their metadata were used as published, without injecting duplicate variants.

Run the three standalone Data-Juicer recipes from this branch. All use the same word MinHash settings with 256 permutations, 32 bands, eight rows per band, and five-word shingles. Presort uses the existing `topk_specified_field_selector` with `top_ratio: 1.0` before MinHash. The score-aware policy chooses a representative after grouping.

| Policy | Median full-session input rows/s | Output order | Representatives retained |
| --- | ---: | --- | ---: |
| Earliest row | 1,282.99 | Input | 27,232 |
| Score-aware MinHash | 1,283.17 | Input | 27,232 |
| Presort, then MinHash | 1,084.12 | Descending score | 27,232 |

The benchmark includes Python startup, Parquet load, all operators, export, and shutdown. Three cycles ran on Windows with four Data-Juicer workers, rotating arm order. Score-aware MinHash processed 18.4% more input rows per second than presort. Both score-based recipes exported the same complete records. All repeats within each policy produced byte-identical Parquet. The process-tree memory sampler exited as the recipe PID disappeared on several runs. The raw receipt records the sampled high-water values and they are not used to claim a memory improvement. [Per-run results](recipe-results.json)

## What changed in the data

The band audit independently rebuilt all components from Data-Juicer's computed signatures and reproduced each policy's selection. It found 3,603 components with more than one row, including 1,809 made entirely of exact-text copies. From the earliest-row baseline to either score-based policy, 332 representatives changed, including 197 that switched source domain. The total number of retained hosts was 397 for all policies. The mean repetition score increased from 0.98896 to 0.98908 on the retained corpus.

The counts below compare each suppressed row with that component's chosen representative using exact Jaccard of casefolded five-word shingle sets. There are 5,536 comparisons per policy.

| Jaccard threshold | Earliest-row pairs below threshold | Score-based pairs below threshold |
| --- | ---: | ---: |
| 0.50 | 307 | 128 |
| 0.70 | 672 | 630 |
| 0.80 | 956 | 1,057 |

These are similarity diagnostics on the kept and dropped pairs. They do not label duplicate precision or recall. A minimum exact Jaccard of 0.70 between the two proposed representatives would accept 272 of the 332 swaps and retain 57.8% of their total score increase. This is an offline comparison using the observed candidates. [Audit receipt](audit.json)

## Equal-budget model comparison

Group-level splitting keeps each complete MinHash component on either the train or holdout side. The seed-822 split has 24,509 training groups and 2,723 held-out groups. The two training files are ordered by the same component IDs, with 296 representative substitutions. Both policies use one shared holdout file.

On the 67,456-parameter byte-level model, each policy used 983,040 training byte tokens and 73,728 evaluation byte tokens per seed. Mean held-out loss was 2.51166 nats/byte for earliest-row selection and 2.50046 for quality-based selection. The three paired differences (quality minus earliest) were +0.00186, −0.02004, and −0.01543 nats/byte. This small proxy experiment has mixed paired outcomes and does not establish a general pretraining gain. [Per-seed results](model-results.json)

## Reproduce

Use the Python and package versions described in the [previous experiment](../README.md). The throughput runs used four Data-Juicer worker processes on Windows. From the repository checkout, run the following.

```powershell
$root = (Get-Location).Path
$bench = Join-Path $root "benchmarks/document_minhash/quality-representative/ccnews"
$work = "E:/ccnews-minhash"
$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$bench/prepare.py" "$work/fixture"
python "$bench/replay.py" $root "$work/fixture/cc-news.parquet" --output "$work/run" --include-presort --pairs 3 --workers 4
python "$bench/audit.py" "$work/run" "$work/audit.json" --workers 4
python "$bench/../train.py" "$work/model-split/baseline.parquet" "$work/model-split/quality.parquet" "$work/model-split/holdout.parquet" "$work/model-results.json" --steps 1280 --eval-blocks 768
```

Codex executed the benchmark, component audit, and model comparison.
