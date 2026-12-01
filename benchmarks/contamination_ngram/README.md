# Data-Juicer contamination index and n-gram benchmark

This benchmark compares the original persistent-index implementation in Data-Juicer #1279 with an implementation that builds n-gram hashes without materializing every n-gram string. It measures fresh standalone CLI sessions from process launch through JSONL export and exit, including reference index preparation or loading, worker startup and filtering. Peak RSS is the sampled sum for the process tree. Dataset transform caching is disabled on both revisions.

The [reordered score shard replay](reordered-score-shards/README.md) measures strict and row-tolerant archives under one 319-record review budget.

Three [saved-score replays](saved-score-correctness/README.md) check aggregate aliases, persisted numeric scores and compact Parquet review against independent or fresh-text references.

## Reproduce the input

Use the source files and deterministic full-mixture preparation in the [Document MinHash benchmark](../document_minhash/README.md). You can prepare just the input without running MinHash:

```python
from pathlib import Path
from runpy import run_path

minhash = run_path("benchmarks/document_minhash/benchmark_multilingual.py")
sources = minhash["read_corpora"](
    Path("qqp-validation.parquet"), Path("train.jsonl"), Path("paws-x-zh-train.parquet")
)
root = Path("mixed-corpus")
root.mkdir()
minhash["prepare"](root, sources, divisor=1)
```

The contamination harness shuffles the resulting 97,032 records with seed 431, sets aside 35,189 for scoring and indexes the remaining 61,843. It inserts 319 known positives by replacing the text of the first 319 sampled queries with reference text. This tests exact-copy detection. Similarity among the other source records is unlabelled, so the script reports decision parity and injected-copy detection.

## Run

Use the same Python environment for both Data-Juicer checkouts, with `datasets==4.7.0`, PyArrow and psutil. The revisions are recorded in `results.json`. Use a fresh output directory with space for multiple reference indexes and run outputs.

```bash
python benchmarks/contamination_ngram/benchmark_ngram_cli.py \
  --corpus mixed-corpus/input.parquet --before ../original-pr --after ../candidate \
  --output ./contamination-run --workers 2 --repeats 3
```

Cold sessions use an empty index directory. Warm sessions use the same cache entry built by the original revision. Both variants run the same `char` recipe with a 13-character n-gram and a drop threshold of 0.3. Execution order alternates across repetitions. The program checks the digest of every cache entry, the exported records and their stats, and the retained ID order. Finally, two audit sessions set the threshold to 1.0 and compare the scores and output for all queries, including the rows removed from the measured filtering sessions.

## Recorded results

Windows, Python 3.12.14, two data-processing workers. Each cell reports the median of three fresh sessions per revision. The peak RSS columns show the largest sampled process-tree RSS across those sessions.

| Reference index | Original seconds | Updated seconds | Original rows/s | Updated rows/s | Original peak RSS (MiB) | Updated peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 28.011 | 27.022 | 1,256 | 1,302 | 1,259 | 1,268 |
| Warm | 21.966 | 21.618 | 1,602 | 1,628 | 1,248 | 1,247 |

Cold operator preparation fell from 6.038 s to 5.290 s. Both revisions retained the same 8,396 records in the same order and rejected all 319 injected copies. They produced identical index bytes, retained exports and all-row audit stats. The [session results](results.json) include the individual timings and input and output digests.

## Columnar filtering after scoring

The same harness also measures the change that builds the keep mask from the Arrow score column. The baseline already includes n-gram streaming. Both revisions use the same scores and cache format. The optimized standalone route scans the projected stats column in batches without launching a second worker pool for filtering. This revision used the ordinary filter implementation for traced runs and custom predicates.

Use the revisions in [the columnar filtering results](results-columnar-mask.json) as `--before` and `--after` in the same command above. The worker count continues to apply to scoring. The result includes the executor's operator preparation and dataset processing timings from the CLI logs. `dataset_processing_seconds` includes stats setup, scoring, and the final keep-mask scan.

| Reference index | Original seconds | Columnar seconds | Original rows/s | Columnar rows/s | Original peak RSS (MiB) | Columnar peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 26.906 | 23.778 | 1,308 | 1,480 | 1,254 | 1,088 |
| Warm | 21.712 | 18.525 | 1,621 | 1,900 | 1,243 | 1,086 |

All three paired sessions favored the columnar implementation for each cache state. The reference hash, all-row score export, and retained export also match the first experiment's digests.

## Ordered rejection traces from the CLI

The audit revision keeps standalone columnar filtering active with tracing enabled. The main process walks the scored rows in order and writes up to `trace_num` complete rejected samples. The benchmark checks the retained export, the retained statistics, and the trace against the earlier all-row audit export. It also checks byte-identical traces across one and two scoring workers.

Point `--dataset-run` to the completed full columnar filtering run above. Use the revisions in [the trace results](audit-results.json) for the original and traced columnar implementations.

```bash
python benchmarks/contamination_ngram/benchmark_audit_cli.py \
  --dataset-run ./contamination-run --before ../columnar-original --after ../columnar-audit \
  --output ./trace-run --trace-num 319 --repeats 3
```

The Windows reproduction used a separate 1,024-query, 3,072-reference smoke fixture prepared with the columnar harness from the first 4,096 corpus rows. Pass that run directory as `--smoke-run` to include the original worker-proxy failure probes before the timed runs. The timed runs use the same warm index. Each CLI job keeps its temporary Datasets files and logs inside its own output directory.

| Two-worker standalone session | Median wall time | Rows/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Trace off | 20.361 s | 1,728 | 1,094 |
| Trace on, 319 rejection records | 21.687 s | 1,623 | 1,238 |

Each median uses three full CLI sessions with 35,189 queries and 61,843 references. The one-worker traced run took 32.996 s and wrote the same 319 trace records byte for byte. All completed sessions kept the same 8,396 rows and exported identical retained statistics. The prior head failed the Windows trace probes at both worker counts while unpickling the tracer's manager proxy. The completed timing sessions used Python 3.12.14 and Datasets 4.7.0.

## Score-ranked review across Parquet shards

The ranked trace uses a bounded heap to pick the highest overlap ratios, breaking ties by matching n-gram count and then by input position. One standalone recipe lists four ordered Parquet files and assigns all four shards a single 319-row trace budget. The benchmark reshuffles the earlier prepared corpus with seed 239 so the 319 known reference copies are distributed throughout the inputs. The other rows are unlabelled for contamination.

Use the completed columnar filtering run as `--dataset-run` and the two revisions in the [ranked trace results](ranked-trace-results.json).

```bash
python benchmarks/contamination_ngram/benchmark_ranked_trace_cli.py \
  --dataset-run ./contamination-run --before ../input-order --after ../ranked-trace \
  --output ./ranked-trace-run --trace-num 319 --shards 4 --repeats 3
```

| Trace order | Known copies among 319 records | Known-copy recall | Median CLI wall time | Rows/s |
| --- | ---: | ---: | ---: | ---: |
| Input order | 4 | 1.25% | 21.280 s | 1,654 |
| Highest overlap | 65 | 20.38% | 21.726 s | 1,620 |

The six timed sessions used 35,189 queries, two scoring workers, and one warm reference index built from 61,843 reference records. A single-file run produced the same ranked trace bytes as the four-shard recipe. The retained rows and statistics matched across all runs, and a separate audit confirmed score parity for all 35,189 inputs. The warm index checksum and modification time matched across runs.

## Merge a review queue after independent scoring jobs

This benchmark starts four separate Data-Juicer CLI jobs, exports each job's complete pre-filter scores as Parquet, and builds a single queue of 319 records. The scoring jobs use the same reference index and filter settings. The postprocessing tool consumes the original Arrow score values. The full-sort baseline materializes all rows and sorts the rejected ones with the same priorities.

Use the completed four-shard ranked-trace run as `--ranked-run` and the earlier columnar filtering run as `--index-run`. The [review queue results](review-queue-results.json) record the scorer and review tool revisions.

```bash
python benchmarks/contamination_ngram/benchmark_review_queue_cli.py \
  --scorer ../ranked-trace --review ../review-queue --ranked-run ./ranked-trace-run \
  --index-run ./contamination-run --output ./merge-review-run --repeats 5
```

| Merge implementation | Median CLI wall time | Input rows/s | Peak process-tree RSS (MiB) |
| --- | ---: | ---: | ---: |
| Full-row sort | 1.053 s | 33,412 | 209 |
| Projected selection | 0.923 s | 38,120 | 169 |

Both queues matched in every field and matched the order of the single-job ranked trace. The four jobs scored 35,189 rows in 41.44 seconds total and retained the same 8,396 records as the combined job. Scoring and merging took 42.36 seconds for the projected implementation when run serially. A separate 1,024-row smoke test produced the exact expected 31-row queue from the upstream filter's Parquet exports.

## Scale the review queue to 64 scored shards

The follow-up revision shortlists candidates inside each Arrow batch before creating Python heap entries. For a budget of 319, any row outside its batch's first 319 under the same total order cannot enter the global queue. The original workload has 26,793 rejections in 20 batches, and the local shortlist emits 6,380 candidates to the Python heap.

Use the completed review-queue benchmark as `--scored-run` and the revisions in the [scale results](review-queue-scale-results.json).

```bash
python benchmarks/contamination_ngram/benchmark_review_queue_scale.py \
  --scored-run ./merge-review-run --before ../row-heap --after ../batch-shortlist \
  --output ./review-scale-run --copies 16 --budget 319 --repeats 5
```

The larger case copies the same four scored files 16 times to measure scale and exact rank ties across shards. It reuses existing scores and keeps the review budget fixed. The runs include CLI startup, complete candidate selection, and writing the Parquet queue.

| Workload | Full-row sort | Original projected selector | Arrow batch shortlist |
| --- | ---: | ---: | ---: |
| 35,189 rows, 4 shards | 1.046 s / 211 MiB | 0.975 s / 169 MiB | 0.936 s / 169 MiB |
| 563,024 rows, 64 shards | 3.004 s / 907 MiB | 1.301 s / 204 MiB | 1.219 s / 197 MiB |

Each cell gives the median of five runs and the largest sampled process-tree RSS. All methods selected the same 319 rows in the same order, with exact score and payload equality. The scale comparison measures replayed scored inputs during the merge stage.

## Project ranking fields from wide scored shards

This comparison uses the same 64-shard, 563,024-row replay and 319-row review budget. The narrow fixture keeps the original stats struct. The wide fixture adds one synthetic 128-element float32 statistics vector to each row while preserving the real ranking scores and row group boundaries. The auxiliary column accounts for 313 MiB of compressed Parquet column data across the wide input. Selected records still include the complete auxiliary vector.

Use the completed review-queue benchmark as `--scored-run` and the revisions in the [projection results](review-queue-projection-results.json).

```bash
python benchmarks/contamination_ngram/benchmark_review_queue_projection.py \
  --scored-run ./merge-review-run --before ../stats-struct --after ../ranking-leaves \
  --output ./review-projection-run --copies 16 --vector-width 128 --budget 319 --repeats 5
```

| Workload | Read the stats struct | Read the ranking fields |
| --- | ---: | ---: |
| Narrow scored shards | 1.254 s / 203 MiB | 1.238 s / 207 MiB |
| Wide scored shards | 1.795 s / 281 MiB | 1.478 s / 261 MiB |

Each cell reports median CLI wall time and max sampled RSS across five runs. Both methods produced the same 319 full records within each fixture, and the narrow and wide fixtures selected the same IDs in the same order with exact score and count equality. The benchmark measures the review merge stage on previously scored inputs.

## Validate score provenance across independent jobs

Replay the same four input shards from the ranked-trace experiment and the reference JSONL from the columnar-mask experiment. Use the prior review-queue run for the unsigned scores and output queue. The [provenance results](review-queue-provenance-results.json) record the source hashes, tested revision, and process wall times.

```bash
python benchmarks/contamination_ngram/benchmark_review_queue_provenance.py \
  --checkout ../review-provenance --ranked-run ./ranked-run \
  --index-run ./columnar-mask-run --legacy-run ./merge-review-run \
  --output ./review-provenance-run
```

Each Data-Juicer job builds its reference index independently and records the scoring digest. The replay compares every overlap ratio, match count, and row ID with the prior scores. It compares the 319 selected records with the prior queue, excluding the new digest field. Two additional scoring jobs use a different reference and a different normalization setting, respectively. The strict merge must reject each mismatch and unsigned inputs without replacing the previously published queue.

### Measure the cost of strict provenance

Use one Data-Juicer checkout at the revision in the [paired results](review-provenance-cost-results.json). To replay the same order as the recorded run, supply `combined.parquet` from the ranked-trace experiment and `reference.jsonl` from the columnar-mask experiment.

```bash
python benchmarks/contamination_ngram/benchmark_review_provenance_cost.py \
  --checkout ../review-provenance --query ./ranked-run/combined.parquet \
  --reference ./columnar-mask-run/reference.jsonl --output ./provenance-cost-run
```

Alternatively, replace `--query` and `--reference` with `--corpus mixed-corpus/input.parquet` to prepare the same query and reference collections directly in their original sampling order. This path needs only the public corpus preparation above and the tested checkout.

Each pair uses the same shard boundaries, two workers per scoring job, a 319-record budget, and fresh reference indexes. Strict mode records the digest when scoring and requires it at merge. Execution order alternates across pairs. The total is the sum of subprocess wall times, including startup, four independent index builds, scoring, and the review write. Each pair checks all score and count values and the ordered retained and review records. The review comparison excludes the new provenance field.

| Mode | Median full pipeline | Input rows/s | Max sampled RSS | Scored shard size |
| --- | ---: | ---: | ---: | ---: |
| Unsigned | 77.791 s | 452.4 | 967 MiB | 4,993,151 bytes |
| Strict provenance | 78.516 s | 448.2 | 966 MiB | 7,389,067 bytes |

All three pairs matched all 35,189 scores and counts, the 8,396 retained IDs, and the 319 complete review records after excluding the digest. The strict-minus-unsigned time differences were −0.114 s, +0.387 s, and +0.883 s. The scored Parquet grew by 2,395,916 bytes because the nested digest leaf was stored as uncompressed plain text.

### Isolate dictionary encoding for the digest

```bash
python benchmarks/contamination_ngram/probe_review_provenance_encoding.py \
  --checkout ../review-provenance --run ./provenance-cost-run --output ./encoding-probe
```

The probe rewrites the four already scored shards in two arms, preserving their row groups and applying the same codec and dictionary settings to all other leaves. Enabling dictionary encoding on just the digest reduced those four rewritten files from 7,387,829 to 4,995,361 bytes. The digest column itself went from 2,393,528 bytes to 1,016 bytes. Both arms reproduced every scored record and all 319 review records in order, including the digest. These [probe results](review-provenance-encoding-results.json) measure an isolated PyArrow rewrite. The Data-Juicer CLI writer in the paired benchmark uses the original encoding.

### Check the native exporter with two Datasets writers

[Datasets 5.1.0](https://github.com/huggingface/datasets/releases/tag/5.1.0) enabled compression and dictionary encoding for nested scalar fields. Compare the Data-Juicer lockfile's Datasets 4.8.4 with 5.1.0 using the same already scored inputs and one strict review budget. Supply an isolated overlay containing Datasets 5.1.0 and its compatible Hugging Face Hub version.

```bash
python benchmarks/contamination_ngram/benchmark_review_provenance_versions.py \
  --checkout ../review-provenance --scored-run ./provenance-cost-run \
  --nested-pythonpath ../datasets-5.1-overlay --output ./native-writer-run
```

The script calls Data-Juicer's `Exporter.export_compute_stats` to export all four existing scored shards and then runs the strict review CLI. It checks every row, including the scores and provenance digest, and repeats the merge with alternating old and new physical encodings. All three merges produce the same ordered 319-record review queue on 35,189 scored inputs.

| Datasets writer | Four scored files | Provenance leaf | Digest encoding |
| --- | ---: | ---: | --- |
| 4.8.4 | 7,392,209 bytes | 2,392,976 bytes | Uncompressed, plain |
| 5.1.0 | 4,628,216 bytes | 484 bytes | Snappy, dictionary |

These [native-writer results](review-provenance-writer-results.json) cover exporting previously scored rows through queue output. An initial Windows scoring attempt placed dependencies outside a recognized site-packages directory, so dill tried to serialize NumPy module contents. The full replay below uses a standard virtual environment and verifies both writers from unscored input.

### Replay full CPU scoring and review

Use the [combined validation revision](https://github.com/apex-mochen/data-juicer/commit/189e349186f32d5d38a387d18fc23a763485c5d3) for typed contamination stats and the CPU model-cleanup change. In a standard virtual environment, use Datasets 4.8.4, NumPy 2.2.6, PyArrow 26.0.1, and the core dependencies with Ray. For the second writer, install Datasets 5.1.0 and Hugging Face Hub 1.33.0 into a separate directory named `site-packages`, then pass that directory as the overlay. Dill treats installed modules as references when spawning workers.

```bash
python benchmarks/contamination_ngram/benchmark_review_provenance_versions.py \
  --checkout ../cpu-contamination-replay --scored-run ./provenance-cost-run \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --nested-pythonpath ./writer51/site-packages --workers 2 --output ./full-cpu-review
```

Both arms build the reference index separately in each of four CLI scoring jobs. They export the pre-filter scores and retained records, then write a strict queue. Both runs match all 35,189 complete scored rows, 8,396 ordered retained IDs, and 319 ordered review records from the earlier Datasets 4.7.0 replay. Mixing the old and new encodings also reproduces the full queue.

| Datasets version | Full replay | Input rows/s | Peak sampled process-tree RSS | Scored files |
| --- | ---: | ---: | ---: | ---: |
| 4.8.4 | 64.884 s | 542.34 | 974.6 MiB | 7,389,067 bytes |
| 5.1.0 | 66.908 s | 525.93 | 963.0 MiB | 4,625,074 bytes |

The [full replay report](review-provenance-rescore-results.json) contains one complete run per version. The smaller 5.1.0 files reflect Snappy and dictionary encoding of nested scalar columns. The time samples also include dependency-version differences and independent reference index rebuilds.

The local [CPU cleanup smoke results](cpu-cleanup-smoke-results.json) record the same 96-row filter fixture before and after the cleanup change on upstream main. With PyTorch absent and package indexes disabled, the patched run finishes and its scored intermediate matches the original run's intermediate.

## Reuse a reference index across signed scoring jobs

Use the [combined validation revision](https://github.com/apex-mochen/data-juicer/commit/24e122f10c5ce94f53f4aec9ce66dca0bacfe104), which combines the persistent index in Data-Juicer #1279, the typed scoring and strict review in #1286, and the CPU cleanup in #1287. Use a standard Python virtual environment with Datasets 4.8.4. The inputs and baseline queue are the same as in the full CPU replay above.

```bash
python benchmarks/contamination_ngram/benchmark_review_shared_index.py \
  --checkout ../shared-contamination-index-review \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --baseline ./full-cpu-review/locked_writer --output ./shared-index-review
```

Each trial launches four fresh scoring processes with two workers per job and finishes by merging a strict 319-record queue. The shared-cache arm starts with an empty index directory on every trial, so the first build and cache write are timed. The rebuild arm builds the index in every job. The runner alternates arm order and checks all scored rows, the retained IDs in order, and the full review queue against the recorded baseline. It also verifies the number of index builds from the score-job logs.

| Mode | Median full pipeline | Input rows/s | Median operator preparation | Max sampled RSS |
| --- | ---: | ---: | ---: | ---: |
| Rebuild each reference index | 53.315 s | 660.0 | 23.411 s | 899 MiB |
| Share one cache per trial | 35.613 s | 988.1 | 6.068 s | 900 MiB |

The [raw report](review-shared-index-results.json) records three paired trials with dataset transformation caching disabled. Each shared-cache trial wrote the same 36,414,416-byte index and reduced the number of index builds from four to one. All trials reproduced the 35,189 complete scored rows, 8,396 ordered retained IDs, and 319 ordered review records.

The invalidation probe replaces the reference at the same path using the same byte length and modification time. The two overlap scores change from `[1.0, 0.0]` to `[0.0, 1.0]`. The cache gets a new entry and the score provenance changes. The strict merge rejects the mixed inputs and preserves the previous queue byte for byte. All 37 focused scoring and review tests passed on the combined revision.

## Coordinate concurrent cold cache builds

Use the same standard virtual environment, inputs, and baseline queue as in the preceding experiment. Check out [the uncoordinated revision](https://github.com/apex-mochen/data-juicer/commit/24e122f10c5ce94f53f4aec9ce66dca0bacfe104) and [the coordinated revision](https://github.com/apex-mochen/data-juicer/commit/3148006a00e4035fcf2b39999d41e9b51e6364fd). Both arms start four Data-Juicer CLI jobs concurrently with two workers per job, an empty shared index directory, and dataset transformation caching disabled. The wall time runs from scoring-job launch through writing the strict review queue.

```bash
python benchmarks/contamination_ngram/benchmark_review_concurrent_cache.py \
  --before ../shared-index-before --after ../shared-index-coordinated \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --baseline ./full-cpu-review/locked_writer --output ./concurrent-cache-review
```

| Mode | Median full pipeline | Input rows/s | Index builds per trial | Peak sampled scoring RSS |
| --- | ---: | ---: | ---: | ---: |
| Uncoordinated shared cache | 17.415 s | 2,020.6 | 4 | 3,549 MiB |
| Coordinated shared cache | 16.531 s | 2,128.7 | 1 | 3,501 MiB |

The [raw report](review-concurrent-cache-results.json) includes three paired Windows trials with alternating arm order. All six runs matched all 35,189 complete scored rows, 8,396 ordered retained IDs, and 319 ordered review records. Both revisions wrote checksum-identical indexes. Scoring RSS is the maximum sampled sum for the concurrent scoring processes and their descendants.

The coordinated revision locks by cache key and rereads the cache after acquiring the lock. If the lock is unavailable or the wait times out, the job builds an in-memory index without publishing it to the shared cache. The reference replacement probe reused the same path, size, and modification time. The new contents produced a distinct index and digest, and the strict merge rejected mixed inputs while preserving the existing queue. All 38 focused tests passed on the coordinated revision.

## Reuse exact normalized reference texts during cold builds

Setting `deduplicate_reference_texts: true` in the contamination filter reuses normalized reference text before generating n-grams for a cold index build. The default keeps the original reference hashing path. It keeps up to 65,536 exact strings and 32 MiB of string objects while building the index. Every uncached reference is still hashed. The resulting sorted n-gram index and scores are invariant to repeated reference documents.

Check out [the existing in-place implementation](https://github.com/apex-mochen/data-juicer/commit/c66d235a44f32e177403e50cb8f6d9dc664a6a0a) and [the exact-text prototype](https://github.com/apex-mochen/data-juicer/commit/4dc185251e0615c935027bd4c18cf18ebe9c185e). The prototype enables reuse for every run to measure the trade-off on the original and repeated references. These are integration revisions with the typed scorer, persistent index, and strict review CLI enabled on both sides. On Windows with Python 3.12.14, Datasets 4.8.4, and NumPy 2.2.6, use the same 35,189 queries and 61,843 reference records as above.

```bash
python benchmarks/contamination_ngram/benchmark_review_cold_index.py \
  --before ../inplace-index --reuse-text ../repeated-references \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --copies 2 --repeats 1 --output ./repeat-reference-replay
```

For two pairs on the six-copy stress fixture, use `--copies 6 --repeats 2 --repeated-only --start-order 1` and a new output directory. For a second original-reference pair in reverse order, use `--copies 1 --repeats 1 --repeated-only --start-order 1`. The expanded datasets deliberately repeat real reference records to control repetition. Every trial uses a cold cache, two scoring workers, and a 319-record review budget. The timer covers scoring and writing the strict review queue. Peak sampled RSS is the largest process-tree sample across scoring and merge.

| Reference JSONL | Pairs | In-place pipeline time | Exact-text reuse pipeline time | In-place RSS | Exact-text reuse RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 61,843 lines (original) | 2 | 27.606 s | 28.634 s | 1,165 MiB | 1,154 MiB |
| 123,686 lines (two copies) | 1 | 34.461 s | 30.283 s | 1,177 MiB | 1,084 MiB |
| 371,058 lines (six copies) | 2 | 61.149 s | 30.673 s | 1,167 MiB | 1,172 MiB |

The table reports the median wall time and the highest sampled RSS of the repetitions. The original corpus has only 1,092 extra instances across 61,843 normalized reference records. The prototype was about one second slower on both original-reference pairs, so the production change exposes reuse as an opt-in for references with substantial duplication. For the six-copy workload, operator preparation fell from 39.462 to 9.274 seconds. The scored rows, 8,396 retained IDs in order, and all 319 review records matched exactly across all workloads. Each pair also wrote checksum-identical cache files for the same reference bytes.

The [two-copy run and original pair](review-cold-index-repeated-text-pilot.json), [original-reference repeat](review-cold-index-repeated-text-original-repeat.json), and [six-copy stress runs](review-cold-index-repeated-text-stress.json) include timings, dependency versions, revisions, and input digests.

A separate [compaction pilot](review-cold-index-compaction-pilot.json) compared the original `np.unique` build, the in-place sort in #1226, and blockwise in-place compaction with a growing hash buffer. The original-reference end-to-end times were 26.694, 26.541, and 27.481 seconds respectively. On the six-copy fixture the sampled peak RSS values were 1,402, 1,186, and 1,149 MiB, with end-to-end times of 62.468, 62.245, and 61.515 seconds. The blockwise prototype remains on its [validation revision](https://github.com/apex-mochen/data-juicer/commit/f5249db7cdd4f2f535c8c138e8a2ce5942074f1b).

### Verify the opt-in CLI

Use [the opt-in integration revision](https://github.com/apex-mochen/data-juicer/commit/b53cd002fc8f1945c84df919166734620eb885c9) with the same environment and input files. The `--inplace` and `--reuse-text` paths point to that same revision. Only the latter arm enables `deduplicate_reference_texts` in the Data-Juicer recipe.

```bash
python benchmarks/contamination_ngram/benchmark_review_cold_index.py \
  --before ../inplace-index --inplace ../opt-in-reference-reuse --reuse-text ../opt-in-reference-reuse \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --copies 2 --repeated-only --repeats 1 --enable-reuse-option --output ./opt-in-reference-replay
```

On 123,686 reference records, the previous in-place revision took 34.004 seconds through queue export. The final revision took 33.229 seconds with the default configuration and 29.283 seconds with exact-text reuse enabled. The enabled arm increased throughput from 1,059 to 1,202 queries/s versus the default. Operator preparation fell from 12.373 to 6.684 seconds, and peak sampled process-tree RSS was 1,173 versus 1,157 MiB. The [opt-in report](review-cold-index-opt-in-results.json) contains the three measurements.

All 19 sessions across the compaction, reference repetition, and opt-in runs produced identical complete scored rows, retained ID order, and review queue contents. The opt-in revision passed 38 focused integration tests. The standalone PR branch passed 12 focused tests with model cleanup mocked in the CPU-only test environment.

## Review signed multi-suite scores from independent jobs

Use the [combined validation revision](https://github.com/apex-mochen/data-juicer/commit/c80a55b6f2cb23d83909953d52f4674da9d5c215). It integrates Data-Juicer #1277's named suites with #1279's persistent indexes and #1286's strict Parquet review. In a scoring recipe, set `benchmark_suites` to a mapping from suite names to reference paths and enable `record_score_provenance`. Give all jobs the same `index_cache_dir` and export each job's scores with `stats_export_path`. The Parquet stats store a typed per-suite breakdown and a common digest over the suite names, effective indexes, and scoring settings. The review CLI ranks by the maximum individual suite overlap and keeps the complete score breakdown on selected rows.

```bash
python benchmarks/contamination_ngram/benchmark_multisuite_review.py \
  --checkout ../multi-suite-contamination-review \
  --query ./ranked-run/combined.parquet --reference ./columnar-mask-run/reference.jsonl \
  --prepared-query ./columnar-mask-run/input.parquet --output ./multisuite-review
```

The runner stripes the original 61,843 mixed-language reference records across four named suites and keeps the same 35,189 queries in input order. Each arm starts four independent scoring CLI jobs with two workers per job and an empty shared cache. Operator startup, cold index creation, filtering, Parquet export, and strict review output all contribute to the wall time. Only the scoring batch mode changes. The arm order alternates over three pairs on Windows with Python 3.12.14 and Datasets 4.8.4.

| Scoring mode | Median full pipeline | Input rows/s | Peak sampled scoring RSS |
| --- | ---: | ---: | ---: |
| Scalar | 20.950 s | 1,680 | 3,853 MiB |
| Batched | 16.052 s | 2,192 | 3,409 MiB |

Each complete run built four indexes, one per suite. All six runs produced the same 35,189 complete scored rows, 10,850 retained IDs in order, and the same 319 ordered review records. Each suite's overlap ratios and matching counts also matched its independent single-reference CLI run on all rows. The queue matched a full-sort oracle in every run. The four reference suites are separate for scoring, so the retained count can differ from a single index pooling all references.

The optional prepared-query check verifies the 319 injected exact copies against their original reference texts. All 319 were removed by filtering, and 85 appeared in the finite review queue. Other rows are unlabelled for contamination, so the report gives controlled-copy coverage and score parity.

The replacement probe updates one suite's bytes while preserving its path, length, and modification time. The other suite's index is reused. The updated suite changes the expected scores and the effective provenance. Strict review rejects mixed versions and preserves the existing queue. All 46 focused scoring and review tests passed. The [raw report](multisuite-review-results.json) includes all per-run timings and digests.

## Allocate review slots to a named suite

The review CLI accepts `--reserve-suite NAME COUNT` for a named score in the multi-suite breakdown. Each reservation selects eligible rejections by that suite's ratio, matching count, and input order. A row selected by several reservations occupies one place in the queue. The global priority fills the remaining places and sorts the final queue. The score files, rejection threshold, and total review budget stay the same.

```bash
python tools/postprocess/contamination_review.py \
  --shards scored-00.parquet scored-01.parquet scored-02.parquet scored-03.parquet \
  --threshold 0.3 --budget 319 --require-score-provenance \
  --reserve-suite gsm8k 64 --output review.parquet
```

Use the [reservation integration revision](https://github.com/apex-mochen/data-juicer/commit/7b9d3b4b64fafd5cc8f44a7fcf4fbdc02d18aea2) and the [previous global review revision](https://github.com/apex-mochen/data-juicer/commit/c80a55b6f2cb23d83909953d52f4674da9d5c215). Prepare the pinned [mixed corpus](../document_minhash/README.md) and the ranked-trace query and reference files above. The reference partitioner checks the exact reference texts against the original JSONL before grouping its 61,843 rows into the QQP, GSM8K, and Chinese PAWS-X suites.

```bash
python benchmarks/contamination_ngram/benchmark_review_suite_reservations.py \
  --checkout ../suite-reserved-review --before ../multi-suite-contamination-review \
  --corpus ./mixed-corpus/input.parquet --query ./ranked-run/combined.parquet \
  --reference ./columnar-mask-run/reference.jsonl --prepared-query ./columnar-mask-run/input.parquet \
  --workers 1 --concurrent-jobs 1 --output ./suite-reservation-review
```

Three rounds each run four sequential scoring CLI jobs against a cold shared index cache on the same 35,189 inputs. Each round reuses its scored output for both review policies. The published full-pipeline times use that round's common scoring time and each policy's measured review CLI wall time, including startup and Parquet output. Every queue matched a full-sort oracle. The new default global queue also matched the previous CLI exactly.

| Metric | Global ranking | Reserve 64 GSM8K places |
| --- | ---: | ---: |
| GSM8K matches above threshold in the queue | 26 | 64 |
| QQP matches above threshold in the queue | 104 | 98 |
| Chinese PAWS-X matches above threshold in the queue | 189 | 159 |
| Perfect-overlap rows in the queue | 319 | 282 |
| Known injected copies reviewed | 65 | 66 |
| Median review CLI time | 0.909 s | 0.907 s |
| Median score-through-review time | 63.744 s | 63.748 s |

All 319 injected exact copies were removed by the unchanged filter. The reservation trades overall overlap priority for GSM8K coverage. Other rows are unlabelled, and suite match counts can overlap. The [raw report](suite-reservation-results.json) records peak memory, verified inputs, and the queue results for every round.

## Reuse the merged multi-suite index across scoring jobs

The [shared-block revision](https://github.com/apex-mochen/data-juicer/commit/d063ed3cbc5dfe3e8f5ea15f1f7fb258130b254c) extends the existing `index_cache_dir` setting to merged suite blocks. A block stores the sorted n-gram values and their suite membership masks in two contiguous arrays. The cache key binds the on-disk version, effective named indexes, scoring settings, and block offset. Independent processes recheck the same cache entry after acquiring its lock. Cache writes are atomic and checksum-validated. The per-reference caches and merged-block caches use separate file names.

```bash
python benchmarks/contamination_ngram/benchmark_shared_suite_index.py \
  --before ../suite-reserved-review --after ../shared-suite-index \
  --prepared-run ./suite-reservation-review --output ./shared-suite-index-review
```

Use the earlier suite-reservation run as input. Each arm uses the same 35,189 rows, four independent scoring jobs, two workers per job, and a strict 319-record review queue with 64 GSM8K places reserved. A cold arm starts with an empty shared cache. A warm arm copies the corresponding complete cache outside the timer. Run order alternates across two cold pairs and three warm pairs. Wall time includes spawning the scoring jobs, preparing indexes, scoring, filtering, and producing the review queue.

| Cache state | Per-job merge median pipeline | Shared block median pipeline | Per-job median slowest preparation | Shared block median slowest preparation |
| --- | ---: | ---: | ---: | ---: |
| Cold | 18.778 s | 18.723 s | 6.390 s | 6.462 s |
| Warm | 13.192 s | 12.726 s | 0.491 s | 0.088 s |

Each candidate cold arm merged the suite block once. Each candidate warm arm loaded it with zero merges. The block added 40,966,214 bytes to the local cache. All runs matched every scored row, retained ID, and complete review record from the previous run in order. The focused suite passed 48 tests, including corruption recovery with two simultaneous cache misses and strict review after replacing a reference at the same path, size, and modification time. The [raw report](shared-suite-index-results.json) includes each scoring job's preparation time and the full pipeline timing.

## Review native scored shards with optional payload columns

The `--union-payload-columns` option keeps payload columns from independently produced Parquet shards. The complete score struct must have the same Arrow type in every shard. Same-name payload columns keep their concrete types, with null accepted as a placeholder. Absent payloads are filled with typed nulls on the selected rows. Schema-level layout metadata from Hugging Face or pandas is dropped if the layout changes. Metadata shared by all inputs is retained where it still applies.

```bash
python tools/postprocess/contamination_review.py \
  --shards scored-00.parquet scored-01.parquet scored-02.parquet scored-03.parquet \
  --threshold 0.3 --budget 319 --require-score-provenance --union-payload-columns \
  --output review.parquet
```

Use the [direct union revision](https://github.com/apex-mochen/data-juicer/commit/37f917ec44d6492d84af6331d5c0fe49886fe0af) and the [previous review revision](https://github.com/apex-mochen/data-juicer/commit/d063ed3cbc5dfe3e8f5ea15f1f7fb258130b254c) with the output directory from the suite reservation benchmark.

```bash
python benchmarks/contamination_ngram/benchmark_payload_schema_union.py \
  --before ../shared-suite-index --after ../payload-schema-review \
  --prepared-run ./suite-reservation-review --output ./payload-schema-review
```

Four independent Data-Juicer jobs score the same 35,189 queries, with a different combination of five derived payload columns in each output. Every row's existing fields and complete score struct match the prior native replay. The previous CLI rejects those shards directly. Its measured workflow first aligns and rewrites all scored inputs with PyArrow, then runs strict review. The direct workflow aligns only the selected rows. Both workflows use the same scored inputs and the same 319-record budget with 64 GSM8K places reserved.

| Workload | Align and rewrite, then review | Direct union and review |
| --- | ---: | ---: |
| Native four-shard review, 35,189 rows | 0.976 s | 0.900 s |
| Native score through queue output | 20.201 s | 20.125 s |
| Replay of 64 exports, 563,024 scored rows | 2.522 s | 1.387 s |

Times are medians of three paired review runs including CLI startup and Parquet output. The native pipeline combines the same measured scoring phase with each review run. The 64-shard replay copies the native scored files and measures from scored Parquet through queue export. Both workflows selected identical complete records in all pairs. Datasets 4.8.4 reloaded the 319-record direct queue with all five optional payload columns. All 50 focused tests passed on the integration revision. Tests cover reordered columns, typed nulls, dotted names, incompatible types, and mixed score versions. The [raw report](payload-schema-union-results.json) includes the per-run timings and source checksums.

## Spend one review slot per stable record ID

Use `--unique-id-key id` when scored Parquet shards can overlap, for example after a scoring job is retried. The key must be a non-null string or integer column. Each global or suite shortlist keeps the highest-ranked occurrence of an ID. When several suite reservations pick the same ID, its highest globally ranked reserved occurrence occupies one slot. Global ranking fills the remaining slots with distinct IDs. The per-batch shortlist deduplicates before truncation, and the per-group heaps keep bounded state across shards.

```bash
python tools/postprocess/contamination_review.py \
  --shards scored-00.parquet scored-01.parquet scored-02.parquet \
  --threshold 0.3 --budget 319 --require-score-provenance --union-payload-columns \
  --reserve-suite gsm8k 64 --unique-id-key id --output review.parquet
```

Use the [ID-aware review revision](https://github.com/apex-mochen/data-juicer/commit/79305ab54c05f7333913e16b2e1e1ba1fde1547e) and the [previous review revision](https://github.com/apex-mochen/data-juicer/commit/37f917ec44d6492d84af6331d5c0fe49886fe0af). Reuse the native scored exports and 64-shard replay from the optional payload column benchmark.

```bash
python benchmarks/contamination_ngram/benchmark_unique_review_ids.py \
  --before ../payload-schema-review --after ../distinct-id-review \
  --prepared-run ./payload-schema-review --prepared-query ./columnar-mask-run/input.parquet \
  --output ./unique-id-review
```

All cases use the same 319-slot budget, strict score provenance, optional payload union, and the 64-place GSM8K reservation. The retry fixture appends one exact copy of the third native scored shard. The larger replay copies all four scored shards 16 times. Reported times cover each complete review CLI from scored inputs to queue export, with alternating policy order across three pairs.

| Workload | Distinct IDs by physical-row rank | Distinct IDs with ID-aware rank | Known copies reviewed | Median review time |
| --- | ---: | ---: | ---: | ---: |
| Native exports, 35,189 rows | 319 | 319 | 66 to 66 | 0.902 to 0.897 s |
| One retried shard, 43,986 rows | 251 | 319 | 59 to 66 | 0.906 to 0.917 s |
| 64-shard replay, 563,024 rows | 20 | 319 | 20 to 66 | 1.361 to 1.305 s |

Every ID-aware queue matched the native, disjoint-input baseline record for record and in order. The default ranking on the native inputs also matched the previous CLI. All 53 integrated tests passed, including per-batch duplicates, later higher-scoring occurrences, overlapping suite reservations, and failed validation preserving an existing queue. The [raw report](unique-review-ids-results.json) lists each trial and input checksum.

## Rehearse merging the current pull requests

The [integration revision](https://github.com/apex-mochen/data-juicer/commit/ce85a9cfe9a0eedc8fda5d877aaf8eb66d27945c) includes the exact heads of Data-Juicer #1226, #1277, #1279, #1286, and #1287. A pairwise `git merge-tree` check found six conflicting pairs. Each combination of #1226, #1277, #1279, and #1286 conflicts in the scorer and its test module. #1277 and #1279 also conflict in the default config. #1287 merges cleanly with each of the other heads.

The resolved scorer preserves batched suite scores, persisted indexes, bounded reference text reuse, and typed score provenance. The combined checkout passed 57 focused tests. Four concurrent scoring jobs with two CPU workers each reproduced all 35,189 scored rows, including every suite score, and the 8,701 retained IDs in order. The 319 selected records matched the earlier reservation run in order after projecting out the newly added payload columns.

One complete score-to-review run took 18.200 s, or 1,933 input rows/s. After adding one retried scored shard, ID-aware review restored all 319 baseline records in order and raised distinct IDs from 251 to 319. Its review CLI took 0.956 s versus 0.953 s with physical-row ranking. In the 64-shard overlap replay, ID-aware review restored the same queue from a physical-row queue with 20 distinct IDs. These timings describe one integration replay. The [raw report](landing-rehearsal-results.json) records the exact revisions, conflicts, checksums, and separate scoring and review measurements.

Run the two commands above using the integration checkout for `--after` and `--repeats 1` in each. Use the first command's output directory as `--prepared-run` for the second command, and set `--scale 16` on the first command for the 64-shard replay. Run the focused tests from the integration checkout:

```bash
python -m pytest -q tests/ops/filter/test_benchmark_contamination_filter.py \
  tests/tools/test_contamination_review.py tests/utils/test_model_cleanup.py
```

## Build suite membership while merging reference indexes

The scorer now carries each suite's membership bit through a stable indirect sort and combines the bits for equal hashes with a grouped bitwise OR. This removes the binary search that previously assigned membership after deduplication. The isolated median for assembling 4,584,584 reference hashes fell from 0.402 s to 0.081 s over five runs on each revision. The merged hash and membership arrays had the same checksum.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../contamination-landing --after ../suite-index-membership \
  --prepared-run ./suite-reservation-review --output ./suite-index-membership-run
```

Use the [baseline integration revision](https://github.com/apex-mochen/data-juicer/commit/ce85a9cfe9a0eedc8fda5d877aaf8eb66d27945c) and the [candidate integration revision](https://github.com/apex-mochen/data-juicer/commit/f16eb292fa1039a0201424ce8dd348e7d36d99d8). All arms use the same 35,189 rows, four concurrent native Data-Juicer jobs with two workers each, and one strict 319-record review queue with 64 GSM8K places reserved. Independent scoring jobs each build their own suite index. The shared-cold arms start with an empty shared cache, publish one merged block, and verify equal on-disk checksums.

| Workload | Paired runs | Median baseline | Median candidate | Baseline to candidate throughput | Peak scoring RSS baseline to candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent scoring jobs | 3 | 18.355 s | 18.020 s | 1,917 to 1,953 rows/s | 3,846 to 3,869 MiB |
| Shared cold cache | 2 | 17.817 s | 17.437 s | 1,975 to 2,018 rows/s | 3,838 to 3,762 MiB |

The native replay reproduced every scored row, all 8,701 retained IDs in order, and the exact 319 selected review records. One of the three independent pairs was slightly slower. The integration checkout passed 58 focused tests. The separate #1277 checkout also fixes scalar suite scores being inferred as JSON when inputs lack a stats column. All 19 operator tests passed there with GPU model cleanup stubbed in the local CPU-only harness. The [raw report](suite-index-membership-results.json) records per-run timings, preparation times, and cache checksums.

## Decode n-gram digests in bounded blocks

The contamination scorer packs BLAKE2b digests into blocks of up to 4,096 n-grams and decodes each block as big-endian unsigned integers. The result uses the same native `uint64` representation as before. Character windows still follow Unicode code points, and word windows keep their spaces.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../suite-index-membership --after ../contamination-digest-blocks \
  --prepared-run ./suite-reservation-review --output ./contamination-digest-blocks-run \
  --repeats 3 --shared-repeats 2 --warm-repeats 3
```

Use the [baseline integration revision](https://github.com/apex-mochen/data-juicer/commit/f16eb292fa1039a0201424ce8dd348e7d36d99d8) and the [candidate integration revision](https://github.com/apex-mochen/data-juicer/commit/8f45a823c3afb55c35fec0ea86014af039eb8bea). The four-job replay scores the same 35,189 queries with two workers per job and exports a 319-record review queue. Both warm arms start from the complete cache built by the cold baseline. Neither warm arm builds an index, and the cold merged cache checksums match in every pair.

| Workload | Paired runs | Median baseline | Median candidate | Baseline to candidate throughput |
| --- | ---: | ---: | ---: | ---: |
| Independent scoring jobs | 3 | 18.058 s | 16.553 s | 1,949 to 2,126 rows/s |
| Shared cold cache | 2 | 17.393 s | 16.087 s | 2,023 to 2,187 rows/s |
| Shared warm cache | 3 | 12.004 s | 11.969 s | 2,932 to 2,940 rows/s |

The independent jobs' median slowest preparation time fell from 6.242 s to 4.755 s. Every trial matched all suite scores, 8,701 retained IDs in order, and the full ordered review queue. The integration checkout passed 58 focused tests. The separate #1226 checkout passed 13 operator tests with GPU model cleanup stubbed in the local CPU-only harness. The [raw report](ngram-digest-blocks-results.json) records time, memory, and cache checksums by run.

`benchmark_ngram_digests.py` times the real operator's digest generation, including consumption of the result, after normalizing the inputs. The integrated checkouts took a median 2.586 s and 1.881 s to hash 4,367,224 query n-grams. Run it once per checkout with the same `--prepared-run` and `--repeats 3`.

Add `--join-documents` on both #1226 checkouts to make a synthetic long document from the same public texts. The [previous #1226 head](https://github.com/apex-mochen/data-juicer/commit/471b0e0b7ccd67f3226b3c88a78184433029e9fb) and the [updated head](https://github.com/apex-mochen/data-juicer/commit/9b9a6f5052a0a59712e62ae498143725cf091c19) produced identical hashes for its 4,824,668 n-grams. Median digest time fell from 3.511 s to 2.022 s, and peak process working set fell from 729 MiB to 266 MiB.

## Partition large suite hash lookups by prefix

Large batches already contain sorted, unique hashes. The candidate restricts exact binary searches to reference slices that share the first six bits of each query hash. The partitioned path applies to indexes with at least 262,144 hashes and batches with at least 16,384 query hashes. Smaller and scalar searches use the original NumPy call. Tests check exact positions and hits at prefix boundaries, in empty prefixes, and at the unsigned integer limits.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../contamination-digest-blocks --after ../contamination-prefix-lookups \
  --prepared-run ./suite-reservation-review --output ./contamination-prefix-lookups-run \
  --repeats 2 --shared-repeats 2 --warm-repeats 4
```

All runs scored the same 35,189 rows with a 319-record review budget. Both arms reproduced every suite score, all 8,701 retained IDs in order, and the 319 full review records. The warm runs reused the baseline cache. [Baseline checkout](https://github.com/apex-mochen/data-juicer/commit/8f45a823c3afb55c35fec0ea86014af039eb8bea) · [Candidate checkout](https://github.com/apex-mochen/data-juicer/commit/23b80538aa7ac30798b537b15fe948ce84e7fe35)

| Workload | Paired runs | Median baseline | Median candidate |
| --- | ---: | ---: | ---: |
| Four jobs with independent indexes | 2 | 18.294 s | 18.260 s |
| Four jobs with a shared cold cache | 2 | 17.439 s | 17.380 s |
| Four jobs with the same warm cache | 4 | 13.316 s | 13.311 s |

These runs leave the CLI default `skip_op_error: true` in place, which selects scalar scoring in the two revisions tested here. They serve as a control for the path that keeps row-level fault tolerance. The four-job medians were within 0.4%, with individual warm pairs moving in both directions.

To exercise the candidate lookup in the entire pipeline, pass `--strict-batch` to both arms through the benchmark runner. The runner sets `batch_mode: true` and `skip_op_error: false` on the scorer. Share the default baseline's warm cache across all strict runs. Add `--scoring-jobs 1 --concurrency 1` to collect all four input shards in one job with two workers.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../contamination-digest-blocks --after ../contamination-prefix-lookups \
  --prepared-run ./suite-reservation-review --output ./prefix-lookup-strict-run \
  --repeats 0 --shared-repeats 0 --warm-repeats 4 --strict-batch \
  --warm-cache ./contamination-prefix-lookups-run/shared_cold-0-baseline/index-cache
```

| Warm strict workload | Paired runs | Median baseline | Median candidate | Baseline to candidate throughput |
| --- | ---: | ---: | ---: | ---: |
| Four jobs with two workers each | 4 | 9.284 s | 9.267 s | 3,790 to 3,797 rows/s |
| One job with two workers | 4 | 9.767 s | 9.365 s | 3,603 to 3,757 rows/s |

All four single-job pairs improved, with a median throughput increase of 4.3%. The four-job timings were close. Exact score, retained-ID, review-queue, and shared-cache checks passed in all arms. The integrated checkout passed 59 focused tests, and the #1277 checkout passed 20 operator tests with GPU model cleanup stubbed in the local CPU-only harness. [Per-run data](suite-prefix-lookup-results.json)

To capture the actual query batches from the suite scorer and time exact lookup separately, run this command using the candidate checkout. Both algorithms are evaluated in the same process, with the order alternating by pair.

```bash
python benchmarks/contamination_ngram/benchmark_suite_hash_lookup.py \
  --checkout ../contamination-prefix-lookups --prepared-run ./suite-reservation-review \
  --index-cache ./contamination-prefix-lookups-run/shared_cold-0-baseline/index-cache
```

All 72 captured batches used the partitioned path on the 4,551,798-hash suite index. Across five pairs, median lookup time for 3,866,884 query hashes dropped from 1.335 s to 0.653 s. Both methods returned identical positions and hit masks for every hash.

## Batch suite scoring with row-level error handling

The standalone scorer batches clean rows with the CLI default `skip_op_error: true`. It copies each stats dictionary before scoring. In the revisions measured in this section, a failed batch retries the original rows through the existing row-level scorer, which skips failing rows and preserves their successful neighbors. The filter and tracer continue using their original execution mode. Explicit `batch_mode` settings retain their existing behavior.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../contamination-prefix-lookups --after ../contamination-tolerant-batches \
  --prepared-run ./suite-reservation-review --output ./contamination-tolerant-batches-run \
  --repeats 0 --shared-repeats 2 --warm-repeats 3
```

Both arms use the same 35,189 rows, the default row-level error policy, and a 319-record review budget. The four jobs each use two CPU workers. Every replay retains the same 8,701 IDs in order and produces identical per-suite scores and review records. The cold runs produce byte-identical merged caches. The warm runs reuse the baseline's cache. [Baseline checkout](https://github.com/apex-mochen/data-juicer/commit/23b80538aa7ac30798b537b15fe948ce84e7fe35) · [Candidate checkout](https://github.com/apex-mochen/data-juicer/commit/736fc875c0e1326534b0f1b4ef70baed45b965ec)

| Workload | Paired runs | Median baseline | Median candidate | Baseline to candidate throughput |
| --- | ---: | ---: | ---: | ---: |
| Four jobs with a shared cold cache | 2 | 17.498 s | 10.851 s | 2,011 to 3,243 rows/s |
| Four jobs with the same warm cache | 3 | 13.145 s | 6.728 s | 2,677 to 5,230 rows/s |
| One job with two workers and the same warm cache | 3 | 27.634 s | 7.534 s | 1,273 to 4,671 rows/s |

For one job, pass `--scoring-jobs 1 --concurrency 1 --shared-repeats 0 --warm-repeats 3` and seed `--warm-cache` from the first four-job cold baseline. This run reads all four original input shards in one job. The warm four-job peak scoring process-tree RSS fell from 3,829 MiB to 3,405 MiB. The corresponding one-job peak fell from 1,485 MiB to 942 MiB.

```bash
python benchmarks/contamination_ngram/benchmark_tolerant_suite_batches.py \
  --before ../contamination-prefix-lookups --after ../contamination-tolerant-batches \
  --prepared-run ./suite-reservation-review --output ./tolerant-suite-batches-fault-replay \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache
```

The fault replay injects 26 null stats records into two public-data shards containing 512 rows. This includes an entirely invalid batch and invalid rows on both sides of a worker partition. Two workers per job skipped exactly those 26 rows in both arms, leaving 486 scored rows in order, 92 retained IDs, and the same 319-record review queue. A separate disk-cache check reused scored outputs across work directories and recomputed scores after changing the reference at the same path. The integration suite passed 60 focused tests. The #1277 checkout passed 21 operator tests with GPU model cleanup stubbed in the local CPU-only harness. [Raw timings and fault replay](tolerant-suite-batches-results.json)

## Retry individual scoring errors without recalculating valid rows

The scorer now keeps the scores it computed for valid rows. A failure during normalization, hash generation, or per-row scoring retries that row through the existing scalar scorer. A shared batch operation can still trigger a retry of all original rows. Both paths preserve input ordering and score provenance.

```bash
python benchmarks/contamination_ngram/benchmark_tolerant_suite_batches.py \
  --before ../contamination-tolerant-batches --after ../contamination-row-local-retry \
  --prepared-run ./suite-reservation-review --output ./contamination-row-local-retry-run \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --fault-stride 1024 --repeats 3
```

The fixture injects 36 null stats rows at fixed offsets across all four original shards. Four concurrent jobs use two workers each, a batch size of 1,000 rows, a warm cache, and `skip_op_error: true`. Both revisions skip exactly those 36 rows, produce identical scores for the remaining 35,153 inputs, retain the same 8,695 IDs in order, and return the complete 319-record review queue in the same order. [Baseline checkout](https://github.com/apex-mochen/data-juicer/commit/736fc875c0e1326534b0f1b4ef70baed45b965ec) · [Candidate checkout](https://github.com/apex-mochen/data-juicer/commit/51edee6b93ee5a077309c170b112a345fc564103)

All three noisy-input pairs improved. Median end-to-end wall time fell from 7.532 s to 6.608 s, a 14.0% throughput improvement. Peak scoring process-tree RSS was 3,381 MiB for the baseline and 3,389 MiB for the candidate.

With one invalid row in a 128-row batch, the baseline called the scalar scorer 128 times and the candidate called it once. Both scored the same 127 rows.

In the clean control, three paired runs used the same 35,189 inputs and warm cache. Their median end-to-end times were 6.666 s and 6.596 s, with identical per-suite scores, 8,701 retained IDs, and all 319 review records in order. The 512-row fault replay also matched all 486 scores, 92 retained IDs, and the complete review queue, including when entire batches contained invalid rows.

The integration checkout passed 60 focused tests. The #1277 checkout passed 21 operator tests with GPU model cleanup stubbed in the local CPU-only harness. The new regression also verifies that a failure in the shared batch operation still retries all rows. [Per-run timings and fault checks](row-local-retry-results.json)

## Project payload columns in the review queue

Repeated `--payload-column` options retain the specified top-level fields and the complete score struct, including provenance. Ranking and validation still scan the scored shards. The second pass reads the requested fields from selected row groups. This lets an audit export retain text and identifiers while skipping attachments or embeddings.

Use the four native scored Parquet files from the previous clean, signed suite replay. The wide fixture adds a seeded 16 KiB binary attachment to each of the 35,189 mixed-language scored rows and retains the original row groups. It measures the cost of reading opaque payloads. This attachment is synthetic.

```bash
python benchmarks/contamination_ngram/benchmark_review_payload_projection.py \
  --before ../review-full-payload --after ../review-project-payload \
  --scored-run ./contamination-row-local-retry-clean/shared_warm-0-baseline/jobs \
  --output ./review-payload-projection --bytes-per-row 16384 --repeats 5
```

| Scored input | Full queue median | Projected queue median | Full to projected peak RSS |
| --- | ---: | ---: | ---: |
| Original four shards, 13.2 MiB | 0.962 s | 0.960 s | 169 to 167 MiB |
| Four shards with attachments, 556.9 MiB | 1.159 s | 0.962 s | 554 to 171 MiB |

Each pair times the full review command from process start through the Parquet write and exit. The wide input's median throughput increased from 30,365 to 36,578 scored rows/s, and the queue shrank from 5,314,172 to 84,319 bytes. The ranking policy, 64-seat GSM8K reservation, and 319-record budget are fixed. All ten pairs produced identical ordered IDs, text, and complete scores after selecting the same output fields. [Raw trials and input digests](review-payload-projection-results.json)

## Project scored shards before the review job

Set `stats_export_columns: [id, text]` on the standalone filter to write the ID, text, and complete score struct to the audit Parquet. The retained training export still carries the original payload. This removes large unneeded columns from the data that scoring jobs pass to review.

```bash
python benchmarks/contamination_ngram/benchmark_projected_score_export.py \
  --before ../contamination-row-local-retry --after ../projected-score-export \
  --review-checkout ../review-project-payload --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --output ./score-export-projection --bytes-per-row 16384 --repeats 3
```

The replay starts with 35,189 original mixed-language inputs. It adds the same seeded 16 KiB binary attachment per row before every mode runs. Each trial starts fresh scoring processes for four concurrent jobs, with two workers per job and the same warm reference index. The total includes reading the raw shards, scoring, writing the scored and retained datasets, and running the review CLI through exit. Fixture generation and content checksums are outside the measurement. The three modes rotate across three rounds.

| Output mode | Scored shards | Median review | Median full run | Input rows/s |
| --- | ---: | ---: | ---: | ---: |
| Full scored shards and review | 563.3 MiB | 1.294 s | 8.010 s | 4,393 |
| Projected review | 563.3 MiB | 1.045 s | 7.441 s | 4,729 |
| Projected scored shards and review | 13.2 MiB | 0.988 s | 7.822 s | 4,499 |

Writing projected scored shards removed 97.7% of intermediate bytes on this fixture. The full-run timings do not establish an incremental speedup over projecting only the review. All modes produced identical ordered IDs, text, and per-suite scores, byte-identical retained Parquet files containing all 8,701 retained rows, and identical projected content for all 319 ordered review records. [Raw trials and input digests](projected-score-export-results.json)

## Keep wide payloads out of the score worker caches

The default standalone multi-suite scorer maps a view containing only text and existing stats. The map writes scores and logical input positions, then the operator attaches scores to the original Arrow columns. It keeps the existing row-level path for input stats with known null rows, indexed datasets, and custom formats. The retained dataset and the review budget have the same semantics as before.

```bash
python benchmarks/contamination_ngram/benchmark_projected_score_export.py \
  --before ../projected-score-export --after ../narrow-contamination-stats \
  --review-checkout ../review-project-payload --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --output ./narrow-score-map-wide --compare-scorers --bytes-per-row 16384 --repeats 5
```

Both arms use the same scored-shard and review projection. Run the same comparison with `--bytes-per-row 0 --repeats 3` and a fresh output directory for the original inputs. For malformed input, use `benchmark_tolerant_suite_batches.py` with the same checkouts and `--fault-stride 1024 --repeats 3`.

To inspect the actual worker Arrow caches, run the following once per checkout with its own empty reader-cache directory. This probe includes just the files created by the score map. It checks that rerunning scoring reuses both files and produces the same scores.

```bash
python benchmarks/contamination_ngram/probe_suite_score_cache.py \
  --checkout ../narrow-contamination-stats --input ./narrow-score-map-wide/input/scored-00.parquet \
  --prepared-run ./suite-reservation-review --reader-cache ./score-cache-probe \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache
```

| End-to-end replay | Paired runs | Baseline median | Projected score map median |
| --- | ---: | ---: | ---: |
| 16 KiB synthetic attachment per row | 5 | 7.198 s | 7.199 s |
| Original input | 3 | 6.588 s | 6.563 s |
| Original input with 36 injected null stats rows | 3 | 6.634 s | 6.556 s |

Both revisions produced identical per-suite scores and the same ordered 319-record review queues in all paired runs. The clean and wide replays yielded byte-identical retained Parquet. The fault replay skipped the same 36 rows and retained the same 8,695 IDs. On the wide fixture, peak aggregate scoring RSS fell from 5,816 MiB to 5,169 MiB. In the separate disk-cache check on 8,797 wide rows, the two worker files totaled 141.6 MiB before the change and 2.3 MiB afterward. Both revisions reused the worker files on replay and produced the same score digest. [Raw trials and cache evidence](narrow-suite-score-map-results.json)

## Rehearse landing the latest scoring and review revisions

The [combined checkout](https://github.com/apex-mochen/data-juicer/commit/385cc648140abf4c708379756bf0fd19410cebed) contains the exact PR heads pinned below. Six of the ten pairwise merges report conflicts. The pair #1277 and #1279 conflicts in the default recipe, the base filter, the scorer, and its tests. #1287 merges cleanly with all four other heads. The combined branch retains bounded n-gram hashing, the projected score map, index caching, score provenance, and payload projection.

```bash
python benchmarks/contamination_ngram/benchmark_current_contamination_stack.py \
  --checkout ../current-contamination-stack --prepared-run ./suite-reservation-review \
  --output ./current-contamination-stack-replay \
  --upstream-base 0bb106602bd621e4f84f280580a5a494ca407bc6 \
  --head 1226 9b9a6f5052a0a59712e62ae498143725cf091c19 \
  --head 1277 343da2948e4540825e473e5f083acfbfde2f5f35 \
  --head 1279 b3e3d9d11278ab8f5997ecb64907c78305e91c44 \
  --head 1286 3947d1721b742a105abb35e6d2c6c0c42380cdbc \
  --head 1287 4f747ae54d4bee38824d697dde46077e6fd909ad
```

The replay uses 35,189 original rows, four scoring jobs with two workers per job, projected scored Parquet, and a 319-record review budget with 64 GSM8K places reserved.

| Cache state | Score-to-review time | Retained records | Index work |
| --- | ---: | ---: | --- |
| Empty shared cache | 10.680 s | 8,701 | Three reference indexes and one merged suite block |
| Warm cache | 6.579 s | 8,701 | Reused all four files |
| One reference changed at the same path | 7.632 s | 8,699 | One new reference index and one new merged block |

The cold and warm runs reproduce the same 35,189 ordered scores and 319 ordered review records. After appending the retry of one scored shard, stable-ID review recovered the same 319 records in order. Physical-row ranking allocated those slots to 251 distinct IDs. Updating the reference changed the selected row's overlap ratio from 0 to 1. Mixing one revised scored shard with three earlier shards triggered a provenance error and preserved the existing review Parquet byte for byte.

The combined checkout passed 65 focused tests, covering the scorer, the review CLI, CPU cleanup, and preserving projected score exports during filter fusion. The replay times cover one run per cache state. [Exact heads, merge conflicts, and raw measurements](current-contamination-stack-results.json)

## Prune candidates against the filled review shortlist

After a global or suite shortlist fills, its worst score and count provide a bound for subsequent batches. A later row at the same score and count loses the existing input-order tie-break. Filter those rows column-wise before decoding IDs and creating Python heap candidates. Provenance, ID, and suite score validation still cover every input row.

```bash
python benchmarks/contamination_ngram/benchmark_review_cutoff.py \
  --before ../review-before-cutoff --after ../review-cutoff \
  --scored-run ./current-contamination-stack-replay/cold/jobs \
  --output ./review-cutoff-replay --copies 1 16 64 --repeats 5
```

The scaled cases repeat the four native scored shards in their original order to simulate overlapping retries. Both arms use stable record IDs, a 64-seat GSM8K reservation, a 319-record budget, and projected review output. Timing covers the review CLI from process start through the Parquet write and exit. Candidate counts come from separate instrumented runs.

| Rows and shards | Baseline median | Cutoff median | Baseline to cutoff heap candidates |
| --- | ---: | ---: | ---: |
| 35,189 in 4 shards | 0.960 s | 0.959 s | 7,449 to 1,688 |
| 563,024 in 64 shards | 1.274 s | 1.148 s | 119,184 to 7,388 |
| 2,252,096 in 256 shards | 2.355 s | 1.849 s | 476,736 to 25,628 |

At 256 shards, all five pairs improved and median throughput increased by 27.3%. Peak review RSS across the five trials was 169.5 MiB before and 176.2 MiB after. All pairs returned identical ordered output records, including IDs and the complete score struct. An independent differential replay also matched the baseline on 128 generated cases covering physical and distinct-ID queues, overlapping suite reservations, NaNs, and unsigned counts above the signed 64-bit boundary. [Raw timings and candidate counts](review-cutoff-results.json)

The [updated integration checkout](https://github.com/apex-mochen/data-juicer/commit/dd60647bb4368709fc0ec4f9b971312dd4528da5) passed 67 focused tests. The full 35,189-row score-to-review replay still reproduced the same queue across cold and warm indexes, recovered all 319 records after a shard retry, and rejected a mix of old and revised scores while preserving the existing output. Replay it with the latest integration command above, using the updated checkout and #1286 head `881194175846b340f3b01aff905fa89c11bb0c1e`.

## Share large reference indexes across local scoring workers

When a standalone multi-suite job uses at least four scoring workers and its reference blocks total at least 32 MiB, write one temporary snapshot and let each worker open its own read-only view. A worker receives the scorer configuration, snapshot path, and array layout. The snapshot spans the score map and is cleaned up when the map exits, including when a cached map runs a shard in the parent process. Snapshot creation failures fall back to the original worker callback. The dataset cache fingerprint uses the existing suite signature to identify the effective indexes.

```bash
python benchmarks/contamination_ngram/benchmark_projected_score_export.py \
  --before ../review-cutoff-integrated --after ../suite-worker-index \
  --review-checkout ../review-cutoff-integrated --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --output ./suite-worker-index-four --compare-scorers --bytes-per-row 0 --workers 4 --repeats 5
```

Repeat with `--workers 2 --repeats 3` and a fresh output directory for the control that uses compact fingerprints and the original worker transport. The [baseline checkout](https://github.com/apex-mochen/data-juicer/commit/dd60647bb4368709fc0ec4f9b971312dd4528da5) and [candidate checkout](https://github.com/apex-mochen/data-juicer/commit/806c9e1b069dd1ce21cba0abcdbe473c7874606c) use the same 35,189 mixed-language rows, three reference suites, four concurrent jobs, and 319 review places. The timer includes process startup, scoring, Parquet export, and the review CLI through exit. Run order alternates in each series.

| Workers per job | Paired runs | Median scoring | Median full pipeline | Throughput |
| --- | ---: | ---: | ---: | ---: |
| 4 | 5 | 6.443 to 6.129 s | 7.406 to 7.103 s | 4,751 to 4,954 rows/s |
| 2 | 3 | 5.891 to 5.685 s | 6.854 to 6.641 s | 5,134 to 5,299 rows/s |

The four-worker median throughput rose 4.3%. The slowest round went from 7.554 to 7.302 s. Aggregate process-tree peak scoring RSS was 5,230 MiB for the baseline and 5,201 MiB for the candidate. The isolated `multiprocess.reduction.ForkingPickler` probe serialized 41,000,496 bytes for the projected scorer before the change and 1,648 bytes for the new callback. The temporary snapshot held 40,966,182 bytes. RSS can include shared pages in multiple workers.

All eight pairs matched the ordered per-suite scores, the 8,701 ordered retained IDs, the retained Parquet checksums, and the ordered 319-record review queue. The benchmark ran on Windows with Python 3.12.14 and Datasets 4.8.4. The upstream PR checkout passed 23 operator tests on the local CPU-only machine with the GPU cleanup stub. The integration checkout passed 69 focused tests without the stub. [Paired timings, input checksums, and serialized sizes](suite-worker-index-results.json)

## Verify the complete scored batch before review

Generate the manifest from the expected outputs of the scoring jobs, in their intended order. The manifest pins the shard row counts and SHA-256 digests. Its paths stay relative when the run is moved together. The review CLI checks each shard against the manifest and only publishes a queue after a successful review.

```bash
python benchmarks/contamination_ngram/benchmark_review_shard_manifest.py \
  --checkout ../review-shard-manifest --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --output ./review-shard-manifest-run --repeats 3 --copies 16
```

The [integrated checkout](https://github.com/apex-mochen/data-juicer/commit/3133d8a42f96a9b8d1e4b708c67b0ee33d040d4d) scored the original 35,189 rows in four concurrent jobs with two workers each and a warm reference cache. Scoring and export took 6.217 s and retained 8,701 IDs. The replay then ran each review mode three times in alternating order. Both modes used a 319-record budget, 64 GSM8K places, and stable-ID deduplication. Each timing includes CLI startup and Parquet output.

| Scored input | Direct review median | Manifest review median | One-time manifest creation |
| --- | ---: | ---: | ---: |
| 35,189 rows in 4 real export shards | 0.963 s | 0.965 s | 0.908 s |
| 563,024 rows in 64 shards simulating retries | 1.152 s | 1.357 s | 1.154 s |

All six pairs returned identical ordered queues. Dropping one export from the direct command still wrote a full 319-row queue and displaced 76 IDs selected by the complete run. Manifest review rejected both a missing shard and a replacement with the same number of rows, preserving the existing queue byte for byte. The repeated case reads 212 MiB of Parquet to verify the manifest. [Raw timings, digests, and fault replay](review-shard-manifest-results.json)

## Distribute cold reference index builds across the scoring jobs

A cache-backed multi-suite job first tries each reference lock without waiting. When another job is building a reference, it defers that reference until it has tried the other suites. Each job holds at most one reference lock. The final suite signature and scores still follow sorted suite names.

```bash
python benchmarks/contamination_ngram/benchmark_suite_index_membership.py \
  --before ../review-shard-manifest --after ../concurrent-suite-index \
  --prepared-run ./suite-reservation-review --output ./concurrent-suite-index-replay \
  --repeats 0 --shared-repeats 5 --warm-repeats 3 --workers 2 --concurrency 4
```

Repeat with `--scoring-jobs 1 --concurrency 1 --shared-repeats 2 --warm-repeats 0` and a fresh output directory for the single-job control. The [baseline](https://github.com/apex-mochen/data-juicer/commit/34a9964461613f58c2cd151508cc469bcc4cc448) and [candidate](https://github.com/apex-mochen/data-juicer/commit/8c6ffbe8010764555e941b2048ed5631b8d1af0a) each process the same 35,189 queries against 61,843 references in three suites. The timer includes process startup, scoring, Parquet export, and the signed 319-record review. Both arms start from an empty cache in each cold trial. Both warm arms reuse copies of the same complete baseline cache.

| Workload | Paired runs | End-to-end median | Slowest job preparation median |
| --- | ---: | ---: | ---: |
| Four concurrent jobs, cold | 5 | 11.701 to 8.842 s | 4.845 to 2.080 s |
| Four concurrent jobs, warm | 3 | 7.523 to 7.673 s | 0.105 to 0.106 s |
| One job, cold | 2 | 12.454 to 12.457 s | 4.598 to 4.615 s |

In every four-job cold replay, the baseline built all three reference indexes in a single process. The candidate used three different scoring processes and built each index once. Median end-to-end throughput increased by 32.3% (3,007 to 3,980 rows/s). Peak scoring process-tree RSS was 3,404 MiB before and 3,410 MiB after. All pairs matched every suite score, the 8,701 retained IDs in order, and the 319 selected review records in order. The combined suite block checksums matched. The controls show the measured effect is concentrated in concurrent cold preparation. [Paired timings and builds by job](concurrent-suite-index-results.json)

## Keep the previous scored shard when a retry fails

The standalone exporter stages local single-file filter statistics next to the final path. It publishes the completed file after writing and any configured encryption succeed. The export keeps filter statistics without changing how the exporter handles retained rows.

```bash
python benchmarks/contamination_ngram/benchmark_atomic_stats_export.py \
  --before ../concurrent-suite-index --after ../atomic-stats-export \
  --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --output ./atomic-stats-export-replay
```

The replay scored 35,189 rows in four native Data-Juicer jobs, retained 8,701 IDs, and produced an ordered 319-record review. It then reran the 8,797-row first scoring job in both checkouts. The fault driver wrote one valid Parquet row and raised an `OSError` before the score export completed. Both commands reported failure.

| After the injected write failure | Direct export | Atomic export |
| --- | ---: | ---: |
| Rows visible in the published scored shard | 1 | 8,797 |
| Review rerun with the original manifest | Rejected the changed shard | Reproduced the original 319 records |
| Original scored shard bytes preserved | No | Yes |

A successful retry on each checkout reproduced every score and the ordered review. Both successful replays also matched the original shard checksum. The [standalone change](https://github.com/apex-mochen/data-juicer/commit/1cde3e189b16a25524efa9085a1681c4c0fafe05) and the [verified integration](https://github.com/apex-mochen/data-juicer/commit/bccec58e6ed827b9fff28d30f86980c0644da46e) are pinned separately. [Failure and recovery measurements](atomic-stats-export-results.json)

## Write Parquet scores alongside JSONL training output

The standalone exporter uses the recognized suffix of `stats_export_path` to select the writer. A path without a recognized suffix continues to use the retained export format. An explicit `.parquet` destination in Ray writes a directory of Parquet score shards. Ray continues to write JSON Lines for its other stats destinations.

```bash
python benchmarks/contamination_ngram/benchmark_mixed_score_export.py \
  --before ../atomic-stats-export --after ../mixed-score-export \
  --prepared-run ./suite-reservation-review \
  --warm-cache ./contamination-tolerant-batches-run/shared_cold-0-baseline/index-cache \
  --expected-queue ./atomic-stats-export-replay/atomic/review.parquet \
  --output ./mixed-score-export-replay --repeats 3
```

The [baseline](https://github.com/apex-mochen/data-juicer/commit/bccec58e6ed827b9fff28d30f86980c0644da46e) and [candidate](https://github.com/apex-mochen/data-juicer/commit/a7497f4af39640427c4cd5b0d846acc191a948db) scored the same 35,189 inputs using four concurrent standalone jobs with two workers each. Both arms requested `retained.jsonl` and `scores.parquet` and used the same warm reference cache. The baseline wrote JSON Lines into the requested score paths, which the Parquet manifest rejected. The candidate wrote valid Parquet and reproduced the same ordered 319-record review from the preceding native replay.

All three pairs matched every ordered score and all four retained JSONL files byte for byte. The combined score files shrank from 27,417,595 to 13,875,831 bytes (49.4%). The scoring and export medians were 6.078 s and 5.955 s. One candidate run took 9.87 s. These timings cover the two exports before manifest validation and review.

A local Ray 2.52.0 run with pandas 2.3.3 also exercised the real filter path. The baseline wrote JSON shards under the requested Parquet directory. The candidate wrote a readable Parquet shard containing both scored rows. Both runs retained the same clean row, and the exported score values matched. The automated Ray regression lives in `RayFilterStatsExportTest`. [Replay timings and format checks](mixed-score-export-results.json)

## Batch standalone scoring for one benchmark reference

The single-reference scorer reuses the bounded scoring path used for named suites. It collects row-local distinct hashes, looks up each shared hash once per block, and adds the exact hits back to their rows. Cached scores follow the existing reuse rule. The row-level retry still handles failures. The default row-tolerant standalone path also uses the existing Arrow score projection when the dataset format permits it.

```bash
python benchmarks/contamination_ngram/benchmark_single_reference_batches.py \
  --before ../mixed-score-export --after ../batched-single-reference \
  --prepared-run ./suite-reservation-review --reference ./columnar-mask-run/reference.jsonl \
  --output ./single-reference-batch-replay --jobs 4 --repeats 3
```

Repeat with `--jobs 1 --repeats 2` and a fresh output directory for the single-job comparison. The [baseline](https://github.com/apex-mochen/data-juicer/commit/a7497f4af39640427c4cd5b0d846acc191a948db) and [measured candidate](https://github.com/apex-mochen/data-juicer/commit/d53fb398d17fe3da6a19e23fab45fbdcac4ad7c1) process the same 35,189 queries against the same 61,843-reference file. Each trial starts its processes with a warm copy of the reference index and includes Parquet export and signed review through exit.

| Workload | Paired runs | Median score and export | Median full pipeline | Throughput |
| --- | ---: | ---: | ---: | ---: |
| Four concurrent jobs, two workers per job | 3 | 9.248 to 5.767 s | 10.207 to 6.769 s | 3,448 to 5,198 rows/s |
| One job with two workers | 2 | 17.246 to 6.046 s | 18.194 to 6.931 s | 1,934 to 5,077 rows/s |

All pairs reproduced the full ordered scores, 8,396 retained IDs, and 319 ordered review records. Retained Parquet was byte-identical within each comparison. The four-job median throughput rose 50.8%. The single-job median throughput rose 162.5%. The [upstream PR checkout](https://github.com/apex-mochen/data-juicer/commit/7c220c43a22f70d67aee86142264d7edcd589851) also matched ordered scores and retained rows on a separate 8,797-row native run against its previous head. Its CPU-only run stubbed GPU model cleanup. That checkout passed 25 operator tests and the integration passed 74 focused tests. [Raw timings and verified revisions](single-reference-batches-results.json)

## Project scored Ray Parquet before review

Replay the four raw query shards from the suite-reservation run against the original pooled `reference.jsonl` from the contamination run. The harness attaches seeded 16 KiB binary payloads to the 35,189 real mixed-language records before measurement. Use the same integration revision recorded in the results for both arms. It combines [the Ray projection change](https://github.com/datajuicer/data-juicer/pull/1286) and [the Ray Parquet score writer](https://github.com/datajuicer/data-juicer/pull/1289).

```bash
python benchmarks/contamination_ngram/benchmark_ray_score_projection.py \
  --checkout ../ray-score-projection \
  --inputs ./suite-reservation-run/input-00.parquet ./suite-reservation-run/input-01.parquet \
           ./suite-reservation-run/input-02.parquet ./suite-reservation-run/input-03.parquet \
  --reference ./contamination-run/reference.jsonl \
  --output ./ray-score-projection-run --workers 2 --repeats 3 --budget 319
```

Each arm launches a fresh two-CPU Ray cluster, reads the same input files, builds the reference index, updates the signed scores, and writes scored and retained Parquet. After Ray shuts down, the strict-provenance review CLI writes the 319-record queue. Only the scored writer's column selection changes. The harness checks the full scores and provenance in input order, the complete retained rows including binary fields, and the full ordered review queue. Fixture generation and these parity checks are outside the timed interval.

The measurements use the median of three pairs on Windows with Python 3.12.14 and Ray 2.52.0. Peak RSS is the largest sampled sum across each Ray process tree.

| Score export | Score stage (s) | End-to-end (s) | Rows/s | Scored Parquet (MiB) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All columns | 6.495 | 23.615 | 1,490.1 | 554.9 | 6,631 |
| ID, text and stats | 6.033 | 23.005 | 1,529.6 | 4.8 | 6,650 |

Projection cut scored bytes by 99.13%, and median end-to-end throughput rose 2.65%. The projected arm finished 0.214 to 0.977 seconds sooner in the three pairs. All six runs matched 35,189 signed scores, 8,396 retained training rows, and 319 complete ordered review records. Ray still scored both the export and retained branches, and the local test showed no reduction in sampled peak memory. [Per-run timings and input digests](ray-score-projection-results.json)

## Reuse scored Ray blocks across both outputs

Use the same projected Parquet export in both arms. The benchmark toggles `stats_export_reuse_scored` to share the scored blocks between the early score writer and downstream filtering. Both arms keep the same Arrow schemas and use the same n-gram index and review settings. The candidate executes the blocking steps against a local scored dataset and only publishes it to the executor after the writer succeeds. The Ray regression tests count the rows sent through scoring and retry an injected writer failure on the same input.

Run the projection command above against the integration revision recorded in the reuse results. Add `--compare-reuse --object-store-mib 4096 --payload-bytes 16384`. Use a new directory for each run. The measurement uses Ray 2.52.0 with gRPC support to read the local cluster's spill and restore counters. The runner checks the number of executed scoring plans as well as exact signed scores, retained payloads and ordered review records.

| Scored block reuse | Scoring plans | Downstream write median (s) | End-to-end median (s) | Median rows/s |
| --- | ---: | ---: | ---: | ---: |
| Off | 2 | 6.443 | 22.994 | 1,530.4 |
| On | 1 | 1.142 | 17.826 | 1,974.0 |

Median throughput rose 28.99% in the three paired 4 GiB sessions, with zero bytes spilled. All six runs matched 35,189 signed scores, 8,396 complete retained rows, and the 319 ordered review records. The contamination filter removed all 319 injected exact copies, and the budgeted queue included the same 65 copies on both paths. That audit checks the known positives only. Independently labelled negatives would be needed to compute a false-positive rate. [Raw timings and input digests](ray-score-reuse-results.json)

For the spill test, use the same input with `--object-store-mib 1024 --repeats 2`. The 1 GiB runs reproduced the same signed scores and output records. Median time fell from 44.665 to 28.851 seconds, and median throughput rose from 787.9 to 1,219.8 rows/s. Mean cumulative spilled bytes fell from 9.30 to 5.33 GiB. The spill counter includes repeated spills of the same logical data during execution. [Spill run timings and audit](ray-score-reuse-spill-results.json)

The Windows run with a 2 GiB object store and a 64 KiB payload per input row stopped in the control arm while restoring spilled objects. The raylet reported `CreateFileMapping() failed` with Windows error 1455. An earlier 512 MiB trial timed out while starting the local raylet. Both configurations lack paired results.

## Publish a complete Ray score generation

Use the same four input shards and pooled reference as the score-projection run above. Check out the integration revision listed in the results. For the timing comparison, run the same harness with `--compare-publication --object-store-mib 4096 --payload-bytes 16384`. Both arms reuse scored blocks. The published arm writes a new local generation, records the row counts and SHA-256, then verifies the manifest when running review. The score export median was 6.080 s for the direct writer and 6.045 s for manifest publication. Median end-to-end time was 17.801 s and 17.068 s, respectively. These local trials measure publication overhead and do not isolate an independent speedup. All six sessions executed scoring once and matched all ordered scores, retained data, and the 319 review records. [Paired timing results](ray-score-publication-results.json)

Run the failure replay with the same four raw shards and reference.

```bash
python benchmarks/contamination_ngram/benchmark_ray_score_retry.py \
  --checkout ../ray-manifest-publish \
  --inputs ./suite-reservation-run/input-00.parquet ./suite-reservation-run/input-01.parquet \
           ./suite-reservation-run/input-02.parquet ./suite-reservation-run/input-03.parquet \
  --reference ./contamination-run/reference.jsonl \
  --output ./ray-score-retry-run
```

The replay runs four Ray scoring jobs on a local two-CPU cluster. It injects a failure in the second job after writing 512 real scored records. The legacy flat export gains 512 duplicate IDs. The manifest still points to the original completed export and produces the same ordered queue from all four jobs. A successful retry publishes a different generation with the same complete scores. The new manifest and the saved previous manifest both reproduce the original queue. The direct and manifest review times were 1.018 s and 1.016 s in this replay. [Failure and retry results](ray-score-retry-results.json)

### Discard generations after a failed manifest replacement

Start with the Ray score manifest from the [mixed-executor replay](current-integrated-executor-results.json). Use integration revision `6cc3eb0ed703a70c9562948d6cdc60ce9372dc49` for the control. For the candidate, apply the rollback fix from [Data-Juicer #1289](https://github.com/datajuicer/data-juicer/pull/1289) to the same revision and repeat in a fresh output directory.

```bash
python benchmarks/contamination_ngram/benchmark_ray_manifest_failure.py \
  --checkout ../ray-manifest-publication \
  --source-manifest ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
  --output ./ray-manifest-failure-run --failures 3
```

The replay starts a local two-CPU Ray cluster, verifies the source receipts, and republishes the same 35,189 native scored rows. Each failure is injected at `os.replace` after all Parquet rows and manifest receipts have been written. The control left 15,426,678 bytes across three unpublished generations. The rollback left zero unpublished generations and zero residual bytes. Before the failures, after the failures, after a successful retry, and using a saved earlier manifest, each checkout returned the same 319 ordered review records. The saved and new manifests also resolved all original scores in order. This replay measures disk retention at the publication boundary and reuses precomputed scores. [Raw measurements](ray-manifest-failure-results.json)

## Calibrate on labeled English and Chinese pairs

The replay uses the English and Chinese validation and test splits of [PAWS-X](https://aclanthology.org/D19-1382/), downloaded from the [pinned Google XTREME release](https://huggingface.co/datasets/google/xtreme/tree/9bbaa7cc9806b860402a3dded4e62235006f6f63). PAWS-X labels describe the designated sentence pair. Pair-level precision, recall and false-positive rate use that pairing directly. A pooled contamination index can match other references, so its positive and negative hit rates use the pair labels as proxies.

```bash
revision=9bbaa7cc9806b860402a3dded4e62235006f6f63
mkdir -p ./pawsx-eval
for language in en zh; do
  for split in validation test; do
    curl --fail --location \
      "https://huggingface.co/datasets/google/xtreme/resolve/${revision}/PAWS-X.${language}/${split}/0000.parquet" \
      --output "./pawsx-eval/${language}-${split}.parquet"
  done
done

python benchmarks/contamination_ngram/benchmark_pawsx_calibration.py \
  --checkout ../pawsx-review-groups --corpus ./pawsx-eval \
  --output ./pawsx-calibration-run --repeats 3
```

We remove 1,753 validation pairs with normalized text shared by the official test split. For pooled scoring we exclude annotated negative queries that appear verbatim in their split's reference pool and insert 160 known copies per split. Test coverage includes 3,657 annotated challenge rows, 160 inserted copies and 3,670 unique references. Validation selects character n-gram size and threshold for the highest macro recall subject to a 10% negative hit rate cap in each language. The grid uses n-gram sizes 5, 8, 13 and 20 and threshold steps of 0.01.

| Held-out metric | Reference setting (13, 0.30) | Validation-selected setting (13, 0.85) |
| --- | ---: | ---: |
| Designated-pair false-positive rate | 47.84% | 0.64% |
| Designated-pair paraphrase recall | 61.52% | 9.66% |
| Pooled annotated-negative hit rate | 57.87% | 6.90% |
| Pooled annotated-positive hit rate | 71.02% | 29.65% |
| Pooled inserted copies flagged | 160 / 160 | 160 / 160 |
| Median scoring and unreserved review wall time | 7.070 s | 7.013 s |

The validation-selected rule produced a 13.18% pooled negative hit rate on English test rows and 1.59% on Chinese test rows. Both thresholds produced the same ordered top 319 under global ranking. The separate reservation experiment sets aside 80 Chinese seats within those 319, using the same signed scores and rejection decisions.

| Review metric | Global rank | 80 Chinese seats |
| --- | ---: | ---: |
| Chinese records reviewed | 17 | 80 |
| Chinese annotated positives reviewed | 8 | 39 |
| English annotated positives reviewed | 213 | 159 |
| All annotated negatives reviewed | 15 | 15 |
| Inserted copies reviewed | 83 | 106 |

All six Ray sessions wrote four signed score manifests, and the review outputs matched an independent full-sort oracle for both policies. Reserving seats increased Chinese annotated-positive recall from 0.89% to 4.36% while overall annotated-positive recall fell from 12.27% to 10.99%. The validation-selected arm had median review CLI time of 0.946 s with global ranking and 0.952 s with the reservation. [Input digests, confusion matrices and per-run results](pawsx-contamination-calibration-results.json)

## Trace contamination scores to individual reference documents

The original score counts distinct character n-grams found anywhere in the reference pool. The evidence pass verifies that score and counts how many of the candidate's n-grams occur together in its best individual reference. It indexes only shortlist n-grams and streams the reference JSONL once. The evidence records the source line and reference SHA-256. The original scoring files stay available to the pooled reviewer.

```bash
python benchmarks/contamination_ngram/benchmark_reference_evidence.py \
  --checkout ../contamination-reference-evidence --corpus ./pawsx-eval \
  --paws-run ./pawsx-calibration-run \
  --mixed-manifest ./ray-score-projection-run/round-0-published/scored.parquet/manifest.json \
  --mixed-reference ./contamination-run/reference.jsonl \
  --mixed-query ./contamination-run/input.parquet \
  --output ./reference-evidence-run --repeats 3
```

Run the publication comparison above to generate the mixed `round-0-published` manifest. The PAWS-X validation split selects the smallest window among 319, 638, 1,276 and 2,552 that reproduces the full reference-evidence queue. The benchmark applies that same starting window to held-out PAWS-X and the original 35,189-row mixed workload. It uses a 319-record review budget with the original 0.30 pooled filter threshold throughout. Reported wall time covers the review CLI and the evidence CLI from the signed scored exports through exit. Scoring happened before these measurements.

The exact reference-evidence queue of 319 can be certified with one additional row from the pooled order. If that row's pooled score ranks at or below the reranked cutoff, unseen rows cannot rank higher. Otherwise the benchmark doubles the prefix and retries, comparing the final output to a full evidence pass. PAWS-X pair labels serve as proxies when comparing pooled reference candidates.

| Review outcome | PAWS-X global queue | PAWS-X best-reference rerank |
| --- | ---: | ---: |
| Annotated negative records | 15 | 1 |
| Annotated positive records | 221 | 217 |
| Injected exact copies | 83 | 101 |
| Median wall time | 0.905 s | 1.914 s |

The held-out PAWS-X queue used 638 candidates and matched the order from all 2,513 eligible rows. On the 35,189-row workload, the same 638-candidate window contained 139 of the exact 319. Tail certification rejected 638 and 1,276 and passed at 2,552, where the ordered queue matched a full scan of 26,793 eligible records. That last attempt took 4.36 seconds. The three sequential attempts took 12.04 seconds, and the full evidence pass took 10.75 seconds. [Per-run timings, coverage and input digests](reference-evidence-results.json)

## Certify a review directly from score manifests

Use the same stored Ray manifests, reference files, and full evidence outputs from the previous replay. The single-command arm reads the manifests, selects a bounded pooled shortlist, scans the references once, and writes the certified evidence queue. The two-command arm uses the same candidate ceiling and certification rules, with a Parquet shortlist between the two commands.

```bash
python benchmarks/contamination_ngram/benchmark_manifest_evidence.py \
  --checkout ../certified-reference-review --paws-run ./pawsx-calibration-run \
  --mixed-manifest ./ray-score-projection-run/round-0-published/scored.parquet/manifest.json \
  --mixed-reference ./contamination-run/reference.jsonl \
  --previous-run ./reference-evidence-run --output ./certified-reference-review-run --repeats 3
```

| Workload | Candidate ceiling | First certified prefix | Two commands, median | One command, median |
| --- | ---: | ---: | ---: | ---: |
| PAWS-X holdout | 638 | 355 | 1.883 s | 0.979 s |
| Mixed 35,189 rows | 2,552 | 1,642 | 4.152 s | 3.233 s |

The combined command reduced median wall time by 48.00% and 22.13% respectively, measured from the existing signed manifests through writing the 319-row queue. Both paths used the same limits, produced the same ordered queue and evidence, and matched their prior full evidence pass. A separate mixed-data run with a 638-row limit failed certification and preserved the previous queue byte for byte. Peak process-tree RSS on the mixed run was 243 MiB with two commands and 246 MiB with one. [Raw paired timings and input digests](manifest-evidence-results.json)
## Verify retained Ray Parquet through the public CLI

Run the four query shards from the suite-reservation replay against the pooled reference from the original contamination run. The two integration checkouts contain the same score and review PRs. The [baseline](https://github.com/apex-mochen/data-juicer/commit/d657d20ceb0dd76e72b33cbe301e0f12f356f264) passes the input column list to the Ray exporter. The [candidate](https://github.com/apex-mochen/data-juicer/commit/e8e7993cb5a96551bf3c39c8d7579e19fa1590b9) checks the processed schema when removing generated stats, metadata, and hashes.

```bash
python benchmarks/contamination_ngram/benchmark_contamination_cli_replay.py \
  --checkout ../contamination-cli-replay \
  --compare-ray-checkout ../ray-export-final-schema \
  --inputs ./suite-reservation-review/input-00.parquet ./suite-reservation-review/input-01.parquet \
           ./suite-reservation-review/input-02.parquet ./suite-reservation-review/input-03.parquet \
  --reference ./contamination-run/reference.jsonl \
  --output ./ray-retained-schema-replay --workers 2 --object-store-mib 1024 --budget 319 --repeats 3
```

The harness starts a fresh local Ray session in each scoring CLI, writes the signed score manifest and retained Parquet, and runs the evidence review CLI through exit. The input has 35,189 records. The first standalone-versus-Ray replay reproduced the same 35,189 signed scores and 319 ordered review records in all three pairs. Ray's retained files also contained the internally generated `__dj__stats__` field.

| Paired Ray measure | Baseline | Candidate |
| --- | ---: | ---: |
| Median score-to-review wall time | 20.971 s | 21.061 s |
| Median throughput | 1,678.0 rows/s | 1,670.8 rows/s |
| Largest sampled scoring process-tree RSS | 2,115.4 MiB | 2,109.7 MiB |
| Retained Parquet bytes per run | 1,379,765 | 1,262,824 |

All three Ray pairs matched every signed score, all 8,396 retained records projected to their source columns, and every field of the 319-record ordered review queue. The retained Parquet shrank by 8.48%. Runtime varied by pair, with a 0.090 s median difference. The [raw report](ray-retained-schema-results.json) includes alternated timing order, output digests, and the standalone diagnostic runs.

## Share one reference scan across separate review queues

Several data batches may have separate review budgets and use the same reference and n-gram settings. Build their pooled shortlists independently. The batch evidence command indexes the union of candidate texts, uses one exact scan of the reference JSONL, and certifies each queue against its own pooled boundary before publishing the output directory. The full payload is read one shortlist at a time.

```bash
python benchmarks/contamination_ngram/benchmark_batched_evidence.py \
  --checkout ../batched-reference-evidence \
  --manifest ./ray-retained-schema-replay/round-0/ray_fixed/scored.parquet/manifest.json \
  --reference ./contamination-run/reference.jsonl \
  --full-evidence ./reference-evidence-run/mixed/all-evidence.parquet \
  --output ./batched-evidence-replay --queue-counts 1 2 4 --candidate-window 4096 --budget 319 --repeats 3
```

The [benchmark checkout](https://github.com/apex-mochen/data-juicer/commit/cc7e4343b7e3f9dae5804d16a3143a507044b3ad) uses four native signed score shards covering 35,189 records. The timing starts from prepared pooled shortlists, includes CLI startup, reference verification and Parquet publication, and compares sequential independent jobs with one batched job. Each queue uses 319 places and up to 4,096 candidates plus its proof boundary.

| Independent queues | Separate median | Batch median | Separate to batch peak RSS |
| ---: | ---: | ---: | ---: |
| 1 | 3.457 s | 3.411 s | 256.9 to 254.8 MiB |
| 2 | 6.844 s | 4.224 s | 257.3 to 350.6 MiB |
| 4 | 13.770 s | 5.729 s | 257.0 to 525.9 MiB |

The four-queue median fell 58.39%. All 21 timed queue pairs matched in content, order and certification metadata. Full ranking of the 26,793 eligible records from the prior exact evidence pass reproduced the selected rows and reference evidence for all 21 queues. The [focused patch](https://github.com/apex-mochen/data-juicer/commit/5938d1dc39b367534dac7fde5775687e9e909f74) is based directly on #1286. [Raw timings, input digests, and certified prefixes](batched-reference-evidence-results.json)

## Reduce memory for shared exact evidence

The [compact postings patch](https://github.com/apex-mochen/data-juicer/commit/07236c7bcaa5a152f512c4252100575d11959de1) retains each exact n-gram once in the postings index and stores a query ID directly when only one query uses the gram. Pooled counts come from the distinct reference grams that hit the index. Per-reference counts still identify the best source line, preserving earliest-line resolution for ties.

```bash
python benchmarks/contamination_ngram/benchmark_compact_evidence.py \
  --before ../batched-reference-evidence-review --after ../compact-reference-evidence \
  --prepared-run ./batched-evidence-replay \
  --manifest ./ray-retained-schema-replay/round-0/ray_fixed/scored.parquet/manifest.json \
  --reference ./contamination-run/reference.jsonl \
  --full-evidence ./reference-evidence-run/mixed/all-evidence.parquet \
  --output ./compact-evidence-run --budget 319 --repeats 3 --windows-commit-cap-mib 640
```

Use the previously published `5938d1d` patch as the baseline. The four-queue case uses the same signed shortlists and certifies each withheld boundary. The eight-queue case partitions the four original score shards into eight cohorts and processes all 26,793 eligible rows before keeping 319 per cohort. Runs are paired with alternating order. The timer includes CLI startup, reference parsing and verification, and the complete Parquet publication.

| Workload | Candidate rows | Median before | Median compact | Peak process-tree RSS before and compact |
| --- | ---: | ---: | ---: | ---: |
| One certified queue | 4,097 | 3.448 s | 3.493 s | 255.3 and 211.1 MiB |
| Four certified queues | 16,388 | 5.660 s | 5.767 s | 527.5 and 366.6 MiB |
| Eight full cohorts | 26,793 | 9.293 s | 8.109 s | 836.3 and 508.1 MiB |

All 39 timed queue pairs matched every field, order and Parquet schema metadata, and agreed with the independent full evidence. An additional [Windows Job Object](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information) test set a 640 MiB per-process commit limit. In this test, both arms used one native math-library thread to keep interpreter startup within the limit. The baseline raised `MemoryError` on both repeats and published zero queues. The compact arm wrote all eight correct queues on both repeats. Without the native-thread settings, both arms hit the limit during imports. [Paired measurements and capped run results](compact-reference-evidence-results.json)

## Review scored manifest cohorts in one command

The [cohort manifest patch](https://github.com/apex-mochen/data-juicer/commit/56fa2d6f42cec067d521c4e56f342df8de2b078e) includes the updated #1286 CLI tests and compact postings. It builds and verifies each cohort's shortlist from its manifests, scans the shared reference once, and publishes every verified queue in one directory. The command retains each cohort's independent budget and reference-evidence certificate.

```bash
python benchmarks/contamination_ngram/benchmark_cohort_manifests.py \
  --checkout ../cohort-manifest-evidence \
  --manifest ./ray-retained-schema-replay/round-0/ray_fixed/scored.parquet/manifest.json \
  --reference ./contamination-run/reference.jsonl \
  --full-evidence ./reference-evidence-run/mixed/all-evidence.parquet \
  --output ./cohort-manifest-replay --cohort-counts 1 2 4 --candidate-window 4096 --budget 319 --repeats 3
```

The timer starts from the scored manifests and includes CLI startup, receipt checks, candidate ranking, full reference verification, and Parquet publication. The control runs one CLI per cohort sequentially. The candidate has one CLI for the entire batch.

| Cohorts | Scored rows | Separate median | Shared median | Separate to shared peak process-tree RSS |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8,797 | 3.553 s | 3.518 s | 214.6 to 221.4 MiB |
| 2 | 17,594 | 7.147 s | 4.498 s | 214.8 to 281.4 MiB |
| 4 | 35,189 | 14.192 s | 6.154 s | 215.0 to 386.6 MiB |

All 21 timed queues had the same 319 records, ordering, evidence and certification metadata as the controls. Every ordered queue also matched the independent exact evidence pass over the eligible rows. With a deliberately incorrect checksum in the fourth cohort, the shared CLI exited with an error and published zero queues. [Raw timings and failure result](cohort-manifest-results.json)

## Verify the reference behind an evidence certificate

The [reference binding patch](https://github.com/apex-mochen/data-juicer/commit/4546f8f461af22bd0b2d7cb5c710c0d6b660e6c8) records a digest of the exact reference bytes and evidence settings in each opted-in score row. The strict manifest review checks that digest before admitting or excluding any row. A three-row regression shows why this matters. Adding an exact match for a below-threshold row can change the correct winner even when the previous candidate and its boundary keep the same pooled scores. The strict path rejects that reference, settings changes, and a mismatched digest on an excluded row.

```bash
python benchmarks/contamination_ngram/benchmark_reference_binding.py \
  --checkout ../verified-evidence-runtime \
  --inputs ./suite-reservation-review/input-00.parquet ./suite-reservation-review/input-01.parquet \
           ./suite-reservation-review/input-02.parquet ./suite-reservation-review/input-03.parquet \
  --reference ./contamination-run/reference.jsonl \
  --output ./reference-binding-replay --workers 2 --repeats 3
```

The [runtime checkout](https://github.com/apex-mochen/data-juicer/commit/44fa69fe980de5b6b1a691e7a38a41e6b5ce690e) includes the CPU model-cleanup fix so the ordinary scoring CLI runs without installing GPU dependencies. The CLI scored all 35,189 input records in 31.334 s with two workers and retained 8,396. The harness preserves source order when splitting the scored output into four cohorts and writes row-count and SHA-256 receipts for each.

The three paired review measurements use those same receipts and share a reference scan in both arms. Median score-manifest-to-review wall time was **6.144 s** with score provenance checking and **6.279 s** with the additional reference check. All 12 queues matched in content, order, and evidence. The bound outputs additionally record the verified digest. Changing only the reference file bytes caused the strict CLI to exit before publishing any queue. [Timings, input digests, and failure result](reference-binding-results.json)

## Rehearse the current scoring and review stack

The [combined checkout](https://github.com/apex-mochen/data-juicer/commit/e153109befac313521bb24a0c8b3a297d7bbe0af) contains the exact heads of #1277, #1279, #1286, #1289, and #1290 and the reference-binding follow-on. Five of the ten pairwise merges of the upstream PR heads report conflicts. The combined checkout incorporates the previous integration work. Its additional resolution writes the reference digest in both scalar and batched single-reference scoring, clears an old single-reference digest when a suite scorer recomputes a row, and uses the same Arrow struct field order in standalone and Ray exports.

```bash
python benchmarks/contamination_ngram/benchmark_current_contamination_stack.py \
  --checkout ../current-contamination-integration --prepared-run ./suite-reservation-review \
  --output ./current-multisuite-integration --upstream-base 0bb106602bd621e4f84f280580a5a494ca407bc6 \
  --head 1277 7c220c43a22f70d67aee86142264d7edcd589851 \
  --head 1279 b3e3d9d11278ab8f5997ecb64907c78305e91c44 \
  --head 1286 0106807025e47459dd128100cb5e4e7721d9e6ce \
  --head 1289 34dc1f9b9cdb53ea4e42e05acbc49d4ef71498b4 \
  --head 1290 9e20dcb6a81d20e1c06335b9f2b34a64d9e8f705
```

Four standalone jobs scored 35,189 records against three suites. Cold and warm runs produced identical per-suite scores, 8,701 ordered retained records, and a 319-record queue. End-to-end time was 8.181 s cold and 6.199 s warm. Retrying one shard yielded the same queue with stable-ID deduplication, while physical-row selection returned 251 distinct IDs. Updating one reference added one index and one merged block. Combining new and earlier scores raised a provenance error and preserved the published queue byte for byte.

Rerun the strict single-reference command above with `--checkout ../current-contamination-integration --batch-scoring --index-cache ./bound-index-cache`. The batched checkout scored 35,189 records in 12.057 s. All ordered score values, all 8,396 retained rows, and the four 319-record queues matched the independent scalar checkout. A mismatched reference still prevented every cohort from publishing. [Suite replay and merge conflicts](current-integrated-suite-results.json) · [Single-reference replay](current-integrated-binding-results.json)

Run the earlier public CLI comparison with `--checkout ../current-contamination-integration --require-reference-provenance --repeats 1`. The two executors produced identical scores, retained rows, and a 319-record queue including its physical Arrow schema and certificate metadata. The standalone run took 15.935 s and the local Ray run took 19.375 s. Passing both manifests to one review supplied 70,378 scored rows with repeated IDs. Deduplication recovered the same ordered queue and certificate in 3.343 s. [Executor and mixed-manifest replay](current-integrated-executor-results.json)

## Skip ranking byte-identical verified retries

The [retry patch](https://github.com/apex-mochen/data-juicer/commit/7aaabef5c8f35a6fa97b4e554e6408947ff53da6) keeps the earliest byte-identical shard for ID-aware manifest ranking. All files still undergo row-count and SHA-256 verification and a final version check. Physically distinct files with different contents still compete for review places.

```bash
python benchmarks/contamination_ngram/benchmark_verified_shard_retries.py \
  --before ../review-0106807 --after ../dedup-verified-score-shards \
  --manifest ./current-ray-reference-binding/round-0/ray/scored.parquet/manifest.json \
  --output ./verified-retry-replay --copies 1 2 16 64 --repeats 3
```

The replay copies four native scored Parquet shards to simulate repeated job output. It times fresh CLI sessions from process startup through verification, ranking, and queue publication. Run order alternates. Every run preserves all 319 ordered queue records.

| Copies of the four source shards | Physical input rows | Before median | After median |
| ---: | ---: | ---: | ---: |
| 1 | 35,189 | 0.956 s | 0.950 s |
| 2 | 70,378 | 1.039 s | 0.961 s |
| 16 | 563,024 | 1.794 s | 1.065 s |
| 64 | 2,252,096 | 4.831 s | 1.371 s |

For the verified reference evidence path, use the same command with `--before ../current-contamination-integration --after ../verified-retry-review --reference ./contamination-run/reference.jsonl --copies 64` and a fresh output directory. The [integration checkout](https://github.com/apex-mochen/data-juicer/commit/4077a6fd3857b5c322ecde00dfb75db8274e17a2) reduced median wall time from 8.208 s to 3.737 s. The full ordered queue and certificate matched the unrepeated bound review. Replacing a retry while leaving its old receipt caused both commands to reject publication and preserve the previous output. [Queue timings](verified-shard-retry-results.json) · [Verified evidence timings](verified-shard-retry-evidence-results.json)

## Read legacy score structs in their stored field order

The [score schema patch](https://github.com/apex-mochen/data-juicer/commit/2ee37287af40c278667b3f00fbeacaedb28fe22f) lets `--union-payload-columns` align nested score fields by name. It preserves the first shard's schema, requires matching field types and nullability, and aligns selected rows at export. The [strict evidence integration](https://github.com/apex-mochen/data-juicer/commit/6cc3eb0ed703a70c9562948d6cdc60ce9372dc49) accepts the same option with single or multiple score-manifest cohorts.

```bash
python benchmarks/contamination_ngram/benchmark_score_schema_compatibility.py \
  --before ../verified-retry-review --after ../legacy-score-evidence-review \
  --manifests ./legacy-exports/default/manifest.json ./legacy-exports/ray/scored.parquet/manifest.json \
  --reference ./contamination-run/reference.jsonl \
  --expected-queue ./legacy-exports/default/evidence.parquet \
  --output ./legacy-schema-replay --repeats 3
```

The input manifests came from the two-executor replay on [the integration checkpoint before export order was unified](https://github.com/apex-mochen/data-juicer/commit/f6c128d863d2cde615d54c8824192b49de3a2f56). Each covers 35,189 native rows with the same source reference binding, and the two provenance fields appear in opposite struct order. The original union reader rejected the combination. The timed control verifies the original receipts, rewrites only the mismatched shards using Arrow, then runs strict evidence review. The candidate consumes the original manifests directly.

The three paired runs produced the same 319 records as the original standalone queue, including its Arrow schema, order and certificate metadata. Median manifest-to-evidence wall time was **3.816 s** with the rewrite and **3.343 s** with direct input. A separate cohort run checked that both the mixed-manifest and standalone-only cohorts produce that same exact queue. [Source digests and paired measurements](legacy-score-schema-results.json)

## Bound distinct-ID ranking when retries are sparse

A batch with repeated IDs can lose at most `physical rows - distinct IDs` rows to deduplication. Selecting the first `budget + duplicate rows` in the existing score, count and position order therefore preserves the correct distinct-ID queue. The implementation uses [Arrow partial selection](https://arrow.apache.org/docs/python/generated/pyarrow.compute.select_k_unstable.html) when that prefix fits within one eighth of the batch and uses full sorting for the other batches. Physical row position resolves ties before selection.

```bash
python benchmarks/contamination_ngram/benchmark_review_sparse_ids.py \
  --before ../review-original --after ../review-sparse-ids \
  --source-manifest ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
  --output ./sparse-id-replay --tiles 32 --repeats 5
```

The source is the same 35,189-row native Ray score export from the mixed-executor replay. The scaled cases tile the real scored rows with distinct ID prefixes, inject exact retries within one Parquet row group and shuffle deterministically. Each pair starts a fresh CLI and includes startup, receipt verification, ranking, payload reads and publication. Queues use a 319-ID budget. The benchmark reuses the same source scores and measures the review stage.

| Input rows | Added retry rows | Batch size | Original median | Updated median | Peak RSS before and after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 35,540 | 351 | 2,048 | 0.908 s | 0.911 s | 165.1 and 165.2 MiB |
| 1,137,308 | 11,260 | 32,768 | 1.241 s | 1.259 s | 414.7 and 421.6 MiB |
| 1,137,308 | 11,260 | 1,137,308 | 1.583 s | 1.448 s | 1,413.4 and 1,422.2 MiB |
| 1,632,769 | 506,721 | 1,632,769 | 1.919 s | 1.899 s | 1,600.1 and 1,590.2 MiB |

The sparse single-batch case increased throughput from 718,322 to 785,241 rows/s. On that same workload, the 32,768-row batches still had lower wall time and memory use. The default, 32,768-row and dense cases stayed within 1.5% of their control medians. All 40 queues matched their controls in IDs, order, score values, payload and Arrow schema metadata. [Paired timings and checksums](sparse-id-shortlist-results.json)

## Verify shared scored shards once across cohorts

Several training data cohorts may reuse the same scored partitions. Validate each distinct shard's receipt once per invocation, bind it to the snapshot's file version, and compare every manifest declaration with that verified receipt. Each cohort still builds its own shortlist and proof. The final publication checks the captured versions of the reference, manifests and scored shards.

```bash
python benchmarks/contamination_ngram/benchmark_overlapping_cohort_receipts.py \
  --before ../legacy-score-evidence-review --after ../overlapping-cohort-receipts \
  --manifest ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
  --shared-manifest ./sparse-id-replay/sparse-32k-batch/scores.json \
  --reference ./contamination-run/reference.jsonl \
  --output ./overlap-receipt-replay --repeats 3
```

The native case constructs four cohorts, each omitting one of the four source partitions. The scaled case shares the 1,137,308-row retry fixture from the previous benchmark among four cohorts and adds a different native partition to each. Timing starts with the strict evidence CLI and includes receipt validation, candidate selection, reference proof and publication of all four queues. Scoring was completed before both timing runs.

| Four-cohort workload | Rows summed across cohorts | Input bytes hashed before and after | Median time before and after | Peak RSS before and after |
| --- | ---: | ---: | ---: | ---: |
| Native rolling cohorts | 105,567 | 14.71 and 4.90 MiB | 4.573 and 4.459 s | 255 and 258 MiB |
| Expanded shared pool | 4,584,421 | 557.79 and 143.13 MiB | 5.687 and 5.257 s | 461 and 484 MiB |

The row counts include the shared data once per cohort. The checksum column sums the sizes of the files hashed by each verification strategy. The 24 paired 319-row queues matched in order, scores, source evidence and certificate metadata. A conflicting checksum declared for a previously verified path caused the strict CLI to return an error with zero queues published. A regression test also rewrites a shared shard between cohort selections and checks that version validation aborts the whole batch. [Raw paired timings and rejection result](overlapping-cohort-receipt-results.json)

### Reuse exact shortlists for shared score shards

Both revisions in this replay verify each shared shard's receipt once. The candidate also retains the exact top `candidate_window + 1` rows or distinct IDs for a shared shard. A row outside that prefix has at least that many rows or distinct IDs ahead of it in any cohort containing the shard. Each cohort merges the shard shortlists in its own manifest order, checks the scoring provenance across all its inputs, and keeps its own budget and tail certificate. The cached shortlist is released after the last cohort that uses the shard.

Repeat the preceding command with `--before ../overlapping-cohort-receipts --after ../shared-cohort-ranking --reuse-receipts-in-control` and a fresh output directory. The workloads, receipts, reference file, candidate window and review budget are identical to the receipt replay.

| Four-cohort workload | Rows summed across cohorts | Median time before and after | Peak RSS before and after |
| --- | ---: | ---: | ---: |
| Native rolling cohorts | 105,567 | 4.514 and 4.385 s | 258 and 260 MiB |
| Expanded shared pool | 4,584,421 | 5.268 and 4.201 s | 476 and 516 MiB |

The expanded workflow spent 20.2% less wall time across three alternating pairs. All 24 paired 319-row queues matched in order, scores, reference matches and certificate metadata. Each output carried a verified reference binding and a certificate against the withheld tail. A shared shard with a conflicting receipt still caused the CLI to reject the whole batch. The regression test counts the shared scan, checks ties when a shard changes position across cohorts and verifies provenance across cached and fresh scores. [Raw paired timings and rejection result](shared-cohort-ranking-results.json)

### Read the union of selected payload positions once

For compatible payload layouts, the cohort runner gathers the selected physical offsets for each shared shard and reads that union in one pass. It stages the projected rows in a private Arrow IPC stream, then reconstructs each shortlist in rank order. Each cohort's candidate-window boundary and exact reference certificate still come from its own shortlist. The final publication checks the captured source versions, including shards whose selected rows were staged.

Repeat the same command with `--before ../shared-cohort-ranking --after ../shared-cohort-payload --reuse-receipts-in-control` and a fresh output directory. Both revisions use the same verified receipts and rank the shared shards once. This comparison measures payload materialization while keeping the input scores, reference and 319-row budgets fixed.

| Four-cohort workload | Rows summed across cohorts | Median time before and after | Peak RSS before and after |
| --- | ---: | ---: | ---: |
| Native rolling cohorts | 105,567 | 4.354 and 4.307 s | 254 and 254 MiB |
| Expanded shared pool | 4,584,421 | 4.129 and 3.247 s | 516 and 339 MiB |

The expanded run cut wall time by 21.4% across three alternating pairs. Maximum sampled process-tree RSS fell by 34.4%. The 24 paired 319-row queues matched in row and score order, exact reference evidence and certificate metadata. A conflicting receipt still prevented the entire batch from publishing. The regression suite also checks that rewriting a shared shard after its rows were staged prevents publication. [Raw paired timings and rejection result](shared-cohort-payload-results.json)

### Reuse exact reference evidence across independent runs

Pass `--reference-evidence-cache ./evidence.sqlite3` to reuse exact match records across review commands. The cache keys include the reference bytes, matching settings, Unicode version and candidate text fingerprint. A run with partial coverage scans the reference once for its missing candidates. Cached records include checksums and store integer evidence rather than the candidate text. Each review still validates the scored shards, candidate overlap values, reference binding and its own certificate.

```bash
python benchmarks/contamination_ngram/benchmark_reference_evidence_cache.py \
  --before ../shared-cohort-payload --after ../exact-evidence-cache \
  --manifest ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
  --shared-manifest ./sparse-id-replay/sparse-32k-batch/scores.json \
  --reference ./contamination-run/reference.jsonl \
  --output ./exact-evidence-cache-replay --repeats 3
```

Each repetition invokes three fresh CLI processes. The control scans the reference, the cold run fills an empty SQLite file, and the warm run starts a new process using the populated file. Timing includes startup, scored-shard checks, candidate selection, evidence verification and Parquet publication. Both workload sizes keep four independent 319-record queues and use the same precomputed scores.

| Four-cohort workload | Distinct cached candidates | No cache | Empty cache | Warm cache |
| --- | ---: | ---: | ---: | ---: |
| Native rolling cohorts | 5,354 | 4.343 s | 4.359 s | 1.369 s |
| Expanded shared pool | 129 | 3.370 s | 3.293 s | 1.741 s |

Warm runs reduced median wall time by 68.5% and 48.3% respectively. Both cache modes reproduced every score, ordered record, exact reference match and certificate in all 48 comparisons. SQLite row counts stayed stable across cold and warm runs. Supplying a changed reference to a warm run caused strict score provenance validation to reject the batch before any queue was published. [Raw timings and changed-reference check](reference-evidence-cache-results.json)

### Screen cold reference scans in bounded batches

The scanner uses a bitmap of query-window fingerprints to skip reference positions that cannot match. It checks every surviving window against the full Unicode n-gram. Each window is contained in one reference record, and packed batches retain original line order. Short files, wide n-grams, dense indexes and reference records larger than the character batch use the direct character scan. Whitespace normalization splits on the same Unicode whitespace recognized by the earlier regular expression. [Python string splitting](https://docs.python.org/3/library/stdtypes.html#str.split) · [Python whitespace matching](https://docs.python.org/3/library/re.html)

Repeat the overlapping cohort command with `--before ../exact-reference-evidence-cache --after ../batched-exact-ngrams --reuse-receipts-in-control` and a fresh output directory. Neither arm enables the persistent evidence cache. The measurement includes startup, receipt validation, candidate selection and materialization, scanning the reference, and publication of four independent 319-row certified queues.

| Integration workload | Cold median before and after | Peak RSS before and after |
| --- | ---: | ---: |
| Native rolling cohorts | 4.431 and 3.100 s | 258 and 260 MiB |
| Expanded shared pool | 3.344 and 2.371 s | 349 and 350 MiB |

Both workloads reproduced all 24 paired queues, exact reference matches, score provenance and certificate metadata. The expanded and native cold medians fell by 29.1% and 30.0% respectively. A conflicting receipt prevented all output, and an existing evidence cache from the previous revision reproduced its four certificates with identical database bytes. [Integration replay](batched-exact-ngrams-results.json)

The upstream PR replay isolates the same screening change on the review branch itself. It validates each input manifest and its score provenance, then times one certified 319-record queue per command.

```bash
python benchmarks/contamination_ngram/benchmark_cold_reference_screen.py \
  --before ../review-before-screen --after ../review-with-screen \
  --manifests ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
              ./sparse-id-replay/sparse-32k-batch/scores.json \
  --reference ./contamination-run/reference.jsonl \
  --output ./cold-screen-pr-replay --repeats 3
```

| Scored rows | Cold median before and after | Peak RSS before and after |
| ---: | ---: | ---: |
| 35,189 | 3.634 and 2.620 s | 279 and 284 MiB |
| 1,137,308 | 3.656 and 2.714 s | 457 and 465 MiB |

The exact upstream PR comparison reduced cold wall time by 27.9% and 25.8%, respectively. All 12 output queues, including certified row order and schema metadata, matched their controls. [Exact PR timing and input digests](cold-reference-screen-pr-results.json)

### Reuse evidence for identical normalized candidate text

Candidate rows with equal text after the configured normalization share one exact reference result. Each original input row keeps its own position and ID. The postings index represents single-candidate matches directly and computes pooled coverage from observed grams, so the verifier can release each candidate's temporary n-gram set during construction.

Repeat the exact PR command with `--before ../review-with-screen --after ../review-with-query-reuse --repeats 5` and a fresh output directory. Both revisions use the batched reference screen and validate the same inputs through the complete CLI. The native shortlist contains 4,015 normalized texts across 4,097 candidate rows. The expanded retry shortlist contains 129 normalized texts across the same number of candidate rows.

| Scored rows | Median time before and after | Peak RSS before and after |
| ---: | ---: | ---: |
| 35,189 | 2.652 and 2.644 s | 285 and 231 MiB |
| 1,137,308 | 2.715 and 2.162 s | 465 and 339 MiB |

Across five alternating pairs per workload, the expanded retry case cut median wall time by 20.4% and peak sampled process-tree RSS by 27.1%. The native case kept approximately the same wall time and cut peak sampled RSS by 19.0%. All 20 independently published 319-row queues matched their controls in order, scores, exact reference evidence and certificate metadata. [Exact PR timing and input digests](dedup-exact-evidence-pr-results.json)

### Load wide review fields after certification

The manifest reviewer reads text, stats, and row IDs for the candidate window. It loads the remaining fields at the physical positions of the certified rows. Dictionary-encoded columns stay in the first pass to preserve the original dictionaries when taking the final rows. Final publication still checks the versions of the scored shards and the reference. The regression suite verifies that a failed certification keeps the existing output and skips the deferred payload read.

Use the same native scored manifest and the `round-0-full/scored.parquet` directory from the earlier Ray score-projection replay. The latter contains the 35,189 scored rows with seeded 16 KiB attachments. Write a manifest over those Parquet parts using `--write-shard-manifest` and pass it as the second input below.

```bash
python benchmarks/contamination_ngram/benchmark_cold_reference_screen.py \
  --before ../review-with-query-reuse --after ../review-with-late-payload \
  --manifests ./cross-executor-run/round-0/ray/scored.parquet/manifest.json \
              ./wide-ray-score-manifest.json \
  --reference ./contamination-run/reference.jsonl \
  --output ./late-payload-replay --all-payload --repeats 5
```

Both revisions retain every source column in the certified output. The stopwatch starts with a fresh CLI process and includes the reference scan, scored-shard receipt checks, Parquet reads and publication.

| 35,189-row input | Median time before and after | Peak RSS before and after |
| --- | ---: | ---: |
| Native scored payload | 2.678 and 2.629 s | 231 and 230 MiB |
| Synthetic 16 KiB attachment per row | 3.508 and 3.336 s | 577 and 241 MiB |

Across five alternating pairs, the wide case reduced median wall time by 4.9% and maximum sampled process-tree RSS by 58.2%. All 20 independently published 319-row queues matched in order, scores, payload and certificate metadata. [Exact PR measurements and input digests](late-certify-payload-results.json)

## Review archived Arrow JSON scores directly

This replay starts from four signed score shards with 35,189 rows. It encodes the source score structs as Arrow JSON outside the timed runs. Each timed process verifies the shard manifest and writes a 319-record queue, with 64 slots reserved for `suite_0` and one slot per record ID. The rewrite arm first imports the complete archive into typed Parquet. The direct reader ranks the stored JSON numbers and keeps the selected JSON scores. Timing covers archived review from process launch to exit.

| Archived review | Median wall time | Rows/s | Intermediate scored Parquet per run |
| --- | ---: | ---: | ---: |
| Rewrite to typed Parquet | 1.304 s | 26,995 | 8,104,415 bytes |
| Read Arrow JSON directly | 1.210 s | 29,086 | 0 bytes |

Four alternating pairs ran on Windows with Python 3.12.14, Datasets 4.8.4, and PyArrow 26.0.1. All eight queues matched the full-sort oracle on the 319 complete records, including order and score values. The typed import baseline requires nonempty shards with a consistent score schema. The results cover one corpus, one threshold of 0.3, and one reservation. [Trial results](archived-queue-results.json)

Prepare the pinned mixture under [Reproduce the input](#reproduce-the-input), then run [Columnar filtering after scoring](#columnar-filtering-after-scoring) with `--output ./columnar-mask-run` and [Score-ranked review across Parquet shards](#score-ranked-review-across-parquet-shards) with `--dataset-run ./columnar-mask-run --output ./ranked-run`. Run the signed scorer to obtain the four source shards. [Signed scorer revision](https://github.com/apex-mochen/data-juicer/commit/c80a55b6f2cb23d83909953d52f4674da9d5c215)

```bash
python benchmarks/contamination_ngram/benchmark_multisuite_review.py \
  --checkout ../signed-scorer --query ./ranked-run/combined.parquet \
  --reference ./columnar-mask-run/reference.jsonl --prepared-query ./columnar-mask-run/input.parquet \
  --output ./multisuite-review --jobs 4 --suites 4 --workers 2 --repeats 1
```

Check out the earlier reader as `../archive-before` and the direct reader as `../archive-after`. Pass the scored files in job order. [Earlier reader revision](https://github.com/apex-mochen/data-juicer/commit/a271b33786d67d533f2cbac7ef8c1f25809b9bf3) · [Direct reader revision](https://github.com/apex-mochen/data-juicer/commit/fd5fbfb2eb5d0c1c5f0e89e40c3a606bd71603ba)

```bash
python benchmarks/contamination_ngram/benchmark_archived_queue.py compare \
  ../archive-before ../archive-after ./archive-review \
  ./multisuite-review/0-batched/score-00/scored.parquet \
  ./multisuite-review/0-batched/score-01/scored.parquet \
  ./multisuite-review/0-batched/score-02/scored.parquet \
  ./multisuite-review/0-batched/score-03/scored.parquet --pairs 4
```

The producer smoke runs the actual #1277 scorer and stats exporter on two synthetic records, once with fresh stats and once with prior JSON stats saved and reloaded through Datasets. Both exports contain the same scores. The earlier reader queues the fresh export and rejects the JSON export. The direct reader queues the expected rejected row from the JSON export and preserves its stored stats bytes. [#1277 producer revision](https://github.com/apex-mochen/data-juicer/commit/a6a8a928bbb6e23f8cd2bc6876eb357db102ddc1)

```bash
python benchmarks/contamination_ngram/benchmark_archived_queue.py producer-smoke \
  ../multisuite-scorer ../archive-before ../archive-after ./archive-producer-smoke
```

## Rehearse the exact three-PR scoring and review stack

Use [integration revision 08b33e1](https://github.com/apex-mochen/data-juicer/commit/08b33e1dae957bdd1c64b6d01e7f38e4431b8ea4), which has the pinned heads of [#1277](https://github.com/datajuicer/data-juicer/pull/1277), [#1279](https://github.com/datajuicer/data-juicer/pull/1279), and [#1286](https://github.com/datajuicer/data-juicer/pull/1286) in its Git history. Generate `suite-reservation-review` with the input procedure in [Allocate review slots to a named suite](#allocate-review-slots-to-a-named-suite). The procedure follows the deterministic multilingual input preparation and groups the 61,843 original reference rows into GSM8K, Chinese PAWS-X, and QQP. Then generate `current-contamination-stack-replay` at the earlier [385cc64](https://github.com/apex-mochen/data-juicer/commit/385cc648140abf4c708379756bf0fd19410cebed) from [Rehearse landing the latest scoring and review revisions](#rehearse-landing-the-latest-scoring-and-review-revisions). Both generated directories are inputs to this replay.

Run one cold/warm pair with Datasets 4.8.4, NumPy 2.2.6, psutil 7.2.2, and PyArrow 26.0.1. Use a fresh output directory for each pair.

```bash
python benchmarks/contamination_ngram/benchmark_exact_contamination_integration.py \
  --checkout ../exact-contamination-integration \
  --prepared-run ./suite-reservation-review \
  --recorded-oracle ./current-contamination-stack-replay \
  --output ./exact-contamination-pair
```

Four standalone jobs with two workers each scored 35,189 inputs. Each run wrote SHA-256 receipts for four score shards and generated one 319-record queue by reading the manifest, requiring consistent score provenance, deduplicating by stable ID, and reserving 64 places for GSM8K. The timer includes process startup, score and retained export, manifest creation, and review export. Cold runs start with an empty reference-index cache. The corresponding warm run reuses the three reference indexes.

| Reference index | Median score-to-review | Median input rows/s | Slowest pair entry |
| --- | ---: | ---: | ---: |
| Cold | 13.745 s | 2,560 | 14.046 s |
| Warm | 8.404 s | 4,187 | 8.445 s |

All six runs on Windows with Python 3.12.14 produced byte-identical score and retained Parquet files, manifests, and review files. The 8,701 retained rows and 319 review rows matched the previous replay in order. Numeric scores, matched n-gram counts, text, and text signatures all matched. The two pipeline signature fields, `contamination_ratio_provenance` and `contamination_breakdown.signature`, differed from the earlier integration. Within this integration they were identical across the cold and warm runs. An independent full sort with the same suite reservation produced the same final queue. [Per-run timings and checksums](exact-contamination-integration-results.json)
