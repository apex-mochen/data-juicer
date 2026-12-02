# Selecting low-repetition representatives on CC-News

This replay uses the first 65,536 articles with at least 64 words from the pinned [CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/tree/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text). It uses the published article text, with no generated duplicates. The input shard was reconstructed from HTTP ranges and verified against SHA-256 `5cda9a2b0b40a9c9438ae02168b16beb61e52449a895869515501962c5aeb977`.

Every run computes `__dj__stats__.word_rep_ratio` with Data-Juicer's own five-word repetition filter and keeps the full allowed ratio interval. The two score-based arms either pass that nested metric directly to MinHash with `representative_score_order: min` or run the existing ascending top-k selector before MinHash. The control uses earliest-row MinHash after the same scoring step.

| Recipe | Median full-session rows/s | Median MinHash time, seconds |
| --- | ---: | ---: |
| Existing ascending selector then MinHash | 1,249.27 | 31.693 |
| MinHash with the lower score preferred | 1,330.97 | 29.345 |

There were three alternating pairs. Median throughput increased by 6.5%. The three paired changes were +7.2%, −2.0%, and +9.6%. Both recipes exported the same 54,643 records and the same word repetition score for each record. In-cluster selection preserved input order. The single-run earliest-row control retained the same number of rows. The score-based recipe replaced 550 representatives, and mean word repetition on the retained set decreased from 2.002% to 1.985%. This metric describes word repetition in this corpus.

## Reproduce

Use Windows, Python 3.12.14, Datasets 4.7.0 and PyArrow 26.0.1 as in the [preceding replay](../README.md). Use the exact feature commit cited in the PR. The eight-worker measurement includes scoring, MinHash grouping, export, and Python startup and shutdown.

```powershell
$checkout = "E:/replay/data-juicer"
$scripts = "E:/replay/benchmarks/document_minhash/quality-representative/ccnews"
$work = "E:/ccnews-min-replay"
$env:PYTHONPATH = $checkout
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$scripts/prepare.py" "$work/fixture" --rows 65536
python "$scripts/repetition-score/repetition_replay.py" $checkout "$work/fixture/cc-news.parquet" "$work/run" --workers 8 --pairs 3
```

The fixture SHA-256 and individual recipe timings are in [the results](results.json). Codex executed the comparison.
