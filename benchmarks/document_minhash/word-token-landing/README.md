# Standalone MinHash integration on long public texts

This replay puts three open changes through one production entry point. The batch arm uses #1283. The streaming arm adds #1298. The combined arm additionally adds #1291. The combined checkout resolves overlapping imports and helper placement while preserving the implementations of all three PRs. The full commit IDs are in the result file.

## Input and measurement

Take the first 4,096 queries of the existing QQP, GSM8K and Chinese PAWS-X fixture. The 1 and 4 MiB layouts append six long texts made by joining inputs within each of the three sources, with two exact copies of each text. Each long layout therefore has 4,108 input rows. These mixtures include controlled duplicate groups and expose the long tail while retaining the original short records. The short layout uses the original queries as the control.

Start a new Data-Juicer CLI process for every observation with one local worker. Time includes Parquet loading, space tokenization, 128-permutation hashing, clustering, trace and retained exports, and process exit. The RSS figure sums the sampled resident working sets of the CLI and its child processes. Generate Parquet once per layout and compare complete artifact digests after every run. The first arm in each layout supplies the reference artifact. Caches were disabled for the timed workflow.

| Input | Revision | Repeats | Median wall s | Median rows/s | Median peak RSS MiB | Slowest wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 MiB texts | main | 3 | 20.892 | 196.6 | 825.7 | 23.015 |
| 4 MiB texts | batch | 3 | 12.995 | 316.1 | 876.7 | 13.010 |
| 4 MiB texts | stream | 3 | 12.454 | 329.9 | 835.4 | 12.533 |
| 4 MiB texts | combined | 3 | 11.422 | 359.6 | 831.1 | 11.457 |
| 1 MiB texts | main | 2 | 10.297 | 399.0 | 759.3 | 10.361 |
| 1 MiB texts | batch | 2 | 7.489 | 548.5 | 745.6 | 7.513 |
| 1 MiB texts | stream | 2 | 7.315 | 561.6 | 734.6 | 7.344 |
| 1 MiB texts | combined | 2 | 7.097 | 578.8 | 728.2 | 7.129 |
| Short control | main | 2 | 6.727 | 609.0 | 718.6 | 6.784 |
| Short control | batch | 2 | 5.672 | 722.2 | 683.7 | 5.693 |
| Short control | stream | 2 | 5.714 | 716.8 | 685.2 | 5.718 |
| Short control | combined | 2 | 5.686 | 720.3 | 683.4 | 5.712 |

All 28 sessions reproduced their layout's retained rows and trace file byte for byte. The 4 MiB and 1 MiB layouts retained 2,640 and 2,643 records, respectively. The short control retained 2,637 records. At 4 MiB, the combined patch increased throughput by 82.9% relative to main. The batch arm accounted for most of that increase. Streaming and workspace reuse together raised median throughput by a further 13.8% over batching, with about 46 MiB lower median process-tree RSS. Compared with main, the combined 4 MiB median peak was about 5 MiB higher. At 1 MiB, the combined checkout reduced median peak RSS by 31 MiB relative to main. The short control showed similar runtime across the three patched arms.

The timed recipe uses space tokenization and one local worker. The 1 MiB and short layouts have two observations per arm. The long texts have exact copies by design, allowing the batch path to reuse signatures. The measured scope is this corpus, its duplicate placement and a local process tree.

## Reproduce

Build the public query input from the [corpus recipe](https://github.com/apex-mochen/data-juicer/blob/365b471cafd4031d6863666c195f19e0984c631c/benchmarks/contamination_ngram/persistent-index-recovery/README.md#reproduction). Use [the CLI benchmark helper](https://github.com/apex-mochen/data-juicer/blob/e5570d8fc988ef1426cbc2243ca678be8d7e54f1/benchmarks/document_minhash/benchmark_multilingual.py) and the four checkout revisions recorded in the [raw results](results.json). The benchmark accepts the path to the directory containing the helper module.

```sh
python benchmark_word_stack.py --corpus index-fixture/input.parquet \
  --main upstream --batch batched --stream streamed --combined combined \
  --helpers helpers --output replay
```

The benchmark used Windows, Python 3.12.14, Datasets 4.8.4, NumPy 2.5.5, PyArrow 26.0.1 and psutil 7.2.2. The CLI used the project's CPU dependencies and no model cleanup substitute.

### Regression suites

The combined checkout passed 36 tests on each of Datasets 4.7.0 and 4.8.4. These cover Arrow batching, indexed rows, cache reuse, tokenization at block boundaries, unsigned permutation arithmetic and the Python Ray BTS signature fold. Use the corresponding Datasets pin with the same CPU environment.

```sh
python -m pytest -q tests/ops/deduplicator/test_minhash_streaming_shingles.py \
  tests/ops/deduplicator/test_minhash_blockwise_permutation.py \
  tests/ops/deduplicator/test_ray_bts_minhash_fold.py
```
