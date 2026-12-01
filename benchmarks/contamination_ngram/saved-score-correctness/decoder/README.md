# Match a review queue to the training filter on archived JSON scores

This replay reads one scored Parquet file twice, once through the standalone Data-Juicer training filter and once through the review CLI. The file contains 35,189 GSM8K, QQP and Chinese PAWS-X queries and an Arrow JSON stats column. Its SHA-256 is `597151e63f6f0d08907a8761a8eee42535708b775c015820365b5413fbe73ca9`. The threshold is 0.3.

| Review reader | Full rejected queue | First 319 positions |
| --- | ---: | --- |
| Previous CLI, Python standard JSON decoder | 24,339 | Identical across all modes |
| Updated CLI, default or explicit `stdlib` | 24,339 | Identical across all modes |
| Updated CLI, `--json-score-decoder datasets` | 24,378 | Identical across all modes |

The training filter retained 10,811 rows in input order when run again on that same file. The opt-in queue contains exactly the complementary 24,378 IDs. All 39 additional IDs have a persisted ratio of `0.3`. In the recorded Datasets and pandas versions, the training reader decodes this number as `0.30000000000000004`, which exceeds the threshold. These 39 tied rows fall after the common 24,339 positions. The fixed budget alone would hide the discrepancy.

The verifier computes an independent full sort for each decoder by descending ratio, descending matching n-gram count and original position. It compares entire output rows and their order, and checks schema metadata. It exercises direct shard input and a verified receipt manifest for each reader and budget (16 queue builds per environment). The default and explicit standard decoder both produced byte-identical Parquet to the previous CLI. Both Datasets 4.8.4 and 4.7.0 used pandas 3.1.1, PyArrow 26.0.1 and Python 3.12.14 on Windows. Each run used the same installed library versions for the training reader and queue. Match those versions when replaying an existing training job.

## Reproduce

From the contributor fork, follow the [multi-suite scoring replay](../README.md#multi-suite-scoring-with-renamed-columns) to produce `./alias-check/after/scores.parquet`, `./alias-check/after/retained.parquet` and the four `./multisuite-review/reference-*.jsonl` files. Use the `../score-after` and `../queue-after` checkouts from that procedure. Run with the standalone CPU dependencies and the package versions in the [4.8.4 results](result-4.8.4.json) or [4.7.0 results](result-4.7.0.json).

```bash
git worktree add --detach ../queue-decoder ae97c98d4d0025b2978c6982c138a84660afe258
python benchmarks/contamination_ngram/saved-score-correctness/decoder/replay.py \
    --scores ./alias-check/after/scores.parquet --retained ./alias-check/after/retained.parquet \
    --baseline ../queue-after --candidate ../queue-decoder --train-checkout ../score-after \
    --reference-dir ./multisuite-review --cpu-no-model-cleanup --out ./decoder-check
```

In the CPU-only runs the training replay asserted that the model registry was empty in place of calling CUDA cache cleanup. It used the production filter, index construction, scoring and filtering. The queue timings cover one fresh CLI process from startup through output for each condition. Manifest creation is timed separately. The recorded filter time includes index construction, running the filter and materializing the retained IDs from the loaded input. These single runs measure compatibility and provide no speedup estimate.

The [exact-copy review replay](exact-copy/README.md) locates identical reference documents and uses the same 319 slots to review additional candidates.
