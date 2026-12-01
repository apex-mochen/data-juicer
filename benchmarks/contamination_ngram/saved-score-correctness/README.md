# Contamination scoring and review on saved Parquet data

Three independent replays cover how Data-Juicer handles previously scored records. Each uses 35,189 multilingual queries drawn from GSM8K, QQP and Chinese PAWS-X, and a review budget of 319. The reference sets, thresholds, scoring revisions and ranking rules differ between experiments. Compare each change to its own baseline.

| Review | What the replay checks | Result |
| --- | --- | --- |
| [#1277](https://github.com/datajuicer/data-juicer/pull/1277) | Switch the aggregate score column names on already-scored rows and compare with fresh scores stored in the same Arrow JSON format. | The old run used the wrong aggregate ratio and count on 24,572 rows, retained 9,074 extra rows and matched one of 319 review positions. The updated run matched every score, the 10,811 retained IDs in order and all 319 review positions. |
| [#1279](https://github.com/datajuicer/data-juicer/pull/1279) | Trace the highest-overlap rejects using a saved float32 ratio, with a cold and then reused reference index. | The old ranked export rejected the schema. Both updated exports retained the expected 8,358 rows and matched all 319 independently ranked rows. |
| [#1286](https://github.com/datajuicer/data-juicer/pull/1286) | Rank four compact score files, verify provenance, deduplicate by ID and reserve 64 GSM8K seats. | The old CLI exited on float16 comparison. The updated CLI matched all 319 expected rows, their complete stored scores, types and order. Float32 output matched the independent sort and produced byte-identical Parquet across revisions. |

## Reproduce

Use the benchmark branch of [apex-mochen/data-juicer](https://github.com/apex-mochen/data-juicer/tree/bench/contamination-ngram) for these drivers and a separate worktree for each revision under test. The commands below run from the root of the benchmark checkout with Data-Juicer's standalone CPU dependencies installed. The recorded environment used Windows, Python 3.12.14 and PyArrow 26.0.1. Use a fresh output directory for each invocation.

```bash
git clone --filter=blob:none --branch bench/contamination-ngram https://github.com/apex-mochen/data-juicer.git replay
cd replay
git worktree add --detach ../score-before a6a8a928bbb6e23f8cd2bc6876eb357db102ddc1
git worktree add --detach ../score-after aa84e6e3d19c73ea69afdd9f85e2e4493ddfd41e
git worktree add --detach ../index-before 71da467994997b069e8442d49cf7042c0beb5dab
git worktree add --detach ../index-after be91476ecc6ad13e1d813dc302c8236e1da5a0c2
git worktree add --detach ../queue-before 98fcd0c348473758afc7f12c896a27fa1188c86d
git worktree add --detach ../queue-after 80593f187ff2438f0b7eaf857db08a7ad33ab626
bench=benchmarks/contamination_ngram/saved-score-correctness
```

### Multi-suite scoring with renamed columns

Prepare the four numbered query shards and four reference files using the [signed multi-suite fixture procedure](../README.md#review-archived-arrow-json-scores-directly) and its [fixture generator](../benchmark_multisuite_review.py). Place its output under `./multisuite-review`. The recorded query and reference hashes are in the [stage results](alias-results.json).

```bash
python "$bench/replay_aggregate_aliases.py" --before ../score-before --after ../score-after \
  --queue ../queue-after --fixture ./multisuite-review --out ./alias-check --cpu-no-model-cleanup
```

The two revisits use the same saved rows. The comparison scores the original texts against all four suites with the same Arrow JSON storage. A separate typed-struct run retained 10,850 records, including 39 threshold-boundary records absent from the JSON oracle. The stage results distinguish this existing representation difference from the alias change. Replaying each of the three archived score files through both queue revisions (`98fcd0c`, `80593f1`) reproduced that arm's original queue byte for byte in all six checks. The CPU run guards that the model registry is empty before skipping optional GPU cleanup. To reconstruct the four shards and four references directly, pass `--query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl` in addition to a fresh fixture directory.

### Rank existing float32 scores with the persistent index

Build the 97,032-row [mixed corpus](../README.md#reproduce-the-input). The driver splits it into queries and references, seeds the 319 controlled copies, scores the queries, and rewrites only the persisted ratio to float32. The baseline's untraced scalar path supplies an additional retained-set check. To reuse a prepared run, supply `--scored` and `--reference` in place of `--corpus`.

```bash
python "$bench/persistent_index.py" --before ../index-before --after ../index-after \
  --corpus ./mixed-corpus/input.parquet --output ./index-check --cpu-only
```

The first ranked sessions took 20.68 s cold and 14.24 s warm on the benchmark host. A second replay took 20.81 s and 14.25 s. The baseline could only complete its untraced path with this input, so these timings describe the working configuration. Full stored scores, all retained records and ordered review entries matched a scalar filter and an independent stable sort. [First measurements](persistent-index-results.json) · [Second replay](persistent-index-replay.json)

### Build a review queue from float16 scores

Generate the `cold/jobs/score-*/scored.parquet` files from the [exact three-PR replay](../README.md#rehearse-the-exact-three-pr-scoring-and-review-stack). The input fingerprints in the [raw results](compact-review-results.json) identify the four score files in order. The driver writes two compact copies of these inputs, casting overall and suite ratios to float16 and float32, then compares each copy with a full Python sort of its own stored values. It keeps the full-precision threshold one double-precision step below 0.5. In the small regression, a stored 0.5 qualifies at that threshold and is excluded at exactly 0.5.

```bash
python "$bench/compact_review.py" --before ../queue-before --after ../queue-after \
  --shards ./exact-contamination-pair/cold/jobs/score-00/scored.parquet \
           ./exact-contamination-pair/cold/jobs/score-01/scored.parquet \
           ./exact-contamination-pair/cold/jobs/score-02/scored.parquet \
           ./exact-contamination-pair/cold/jobs/score-03/scored.parquet \
  --output ./review-check
```

Both compact formats had 20,495 eligible rows. Their final ID sequences differ because the stored precision changes ties. Within each format, all 319 selected rows matched that format's oracle. This replay measures queue construction after scoring. Bounded-tail certification retains its separate requirement for double-precision pooled overlap scores.

## Reproduce the training reader's threshold decisions

The [decoder comparison](decoder/README.md) runs the training filter and the review CLI on the same archived JSON scores, checking all eligible IDs as well as the first 319.

## Integration and review history

The three candidate commits are present in the same [integration checkout](https://github.com/apex-mochen/data-juicer/tree/d94825c5aa2c2b82bf4780b0861ea6b774413696). Running the standalone and Ray suites separately passed 98 standalone tests and one real Ray test. An earlier overlapping run on the same host passed 98 of 99 tests and a worker exited with a memory allocation error.

The complete [#1277 description](history/pr-1277.md) and [#1279 description](history/pr-1279.md) are preserved as previously published on GitHub.
