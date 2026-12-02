# Auditing shared contamination review slots

A sample can earn reservations in several benchmark suites and source groups. Retrying a scoring job can produce a second occurrence of the same stable ID. The occurrence that earned a reservation can differ from the row the reviewer sees. The optional `--explain-selection` column records each winning occurrence in the ordered input manifests. [Implementation and regression tests](https://github.com/apex-mochen/data-juicer/commit/d78b89f427bbb5488658e3bffbfd8d2343f5d592)

## Where the 319 review slots went

Four existing scored Parquet shards contain 35,189 distinct IDs from the GSM8K, Chinese PAWS-X and QQP replay. The benchmark retains their texts, IDs, nested scores and provenance. To exercise group reservations, it derives a source label from the assigned ID prefix. Each of the three suites reserves 48 slots and each of the three source groups reserves 24. At an overlap threshold of 0.3, a separate full sort finds 26,488 eligible records.

| Selection | Wins | Distinct reviewed samples |
|---|---:|---:|
| Suite reservations | 144 | 144 |
| Source reservations | 72 | 72 |
| Won both | 49 | 49 |
| Union of reservations | 216 | 167 |
| Global fill | 152 | 152 |

Across 21 complete CLI exports, the full sort matched every one of the 319 selected records in order, including every suite score. The explained output contained 368 reasons. The reasons' types, names and all source coordinates matched the full sort. The two default outputs matched byte for byte.

| Complete review CLI | Median input rows/s | Median elapsed time | Output bytes |
|---|---:|---:|---:|
| Parent `cfd98372` | 38,272 | 0.919 s | 84,532 |
| Current `d78b89f4`, default | 37,922 | 0.928 s | 84,532 |
| Current `d78b89f4`, explanations enabled | 37,952 | 0.927 s | 88,358 |

On Windows, six rounds used all six orderings after a warmup for each arm. Each subprocess timer covered startup, manifest verification, ranking, payload reads, Parquet export and exit. Enabling explanations added 3,826 bytes (4.5%). The ratio of median throughputs changed by +0.08%, while individual rounds ranged from −3.98% to +5.43%. The timings start with score files on a warm filesystem cache. They quantify the cost of the review stage and do not establish a speedup. Semantic contamination rates and time spent by reviewers were outside this replay. [Per-invocation times, checksums and input fingerprints](results.json)

## Retried IDs with indistinguishable payloads

In a separate seven-row example, changing a suite score on an unexported copy of ID X changes how Y earns its seat. Both inputs still produce the same four IDs in the same order, with identical default Parquet bytes. The explained outputs show that Y moved from global fill to suite A and identify which copy of X won each remaining reservation. The 35,189-row corpus itself has unique IDs. [Full-sort evidence for both inputs](retry-case.json)

The generated stress test exercises duplicates across shards and batches, float16/32/64 scores, ties, null counts, NaNs, and colliding suite and group names. Across 180 seeded layouts with 18,207 physical rows, it compares 440 default queues and 440 explained queues against independent sorts and checks 5,262 reasons. [Seeded run at the published revision](oracle-results.json)

## Reproduce

For the synthetic cases, install the Data-Juicer CPU development dependencies, check out `d78b89f427bbb5488658e3bffbfd8d2343f5d592`, and run these commands from that checkout, with `BENCH` pointing to this directory.

```sh
PYTHONPATH="$PWD" python "$BENCH/reason_oracle.py" --work retry --check-explanations
PYTHONPATH="$PWD" python "$BENCH/oracle.py" --seeds 180 --output oracle-results.json --check-explanations
```

For the multilingual replay, prepare the four public score shards using the linked scoring procedure, with `08b33e1` for the scoring integration. Check out the review parent `cfd983720a32f9416eabec3428a8be7e53425de1` in another worktree. The benchmark verifies all four input SHA-256 values and creates the group-labeled shards, manifest and independent expected output before timing. Local runs used Python 3.12.14 and PyArrow 26.0.1. [Pinned fixture preparation and scoring commands](https://github.com/apex-mochen/data-juicer/blob/94fc30252e4ca8457761943afde2a83a5820e89f/benchmarks/contamination_ngram/README.md#rehearse-the-exact-three-pr-scoring-and-review-stack)

```sh
python "$BENCH/benchmark.py" ./exact-contamination-pair/cold "$PWD" ./review-run \
  --baseline ../review-parent --pairs 6
```
