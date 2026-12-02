# Bounded character shingles and normalized signature reuse in Ray MinHash

This replay measures how Data-Juicer's bounded character-shingle workspace and per-batch signature reuse interact when repeated records carry different IDs and attachments. It compares upstream main, each change separately and their combination in fresh Ray sessions. [Bounded shingle workspace, #1293](https://github.com/datajuicer/data-juicer/pull/1293) · [Normalized signature reuse, #1302](https://github.com/datajuicer/data-juicer/pull/1302)

## Workloads and correctness

Both inputs use the same 150 distinct lowercased texts. There are 48 texts each from GSM8K, Chinese PAWS-X and QQP, four seeded ASCII/Chinese texts of 131,081 or 131,082 characters, one seeded 2,097,152-character ASCII text and one additional Unicode case probe. At window size 10 the cutoff examples have 131,072 or 131,073 character windows. The additional probe begins with `İSTANBUL`, whose first letter expands to two code points under Python lowercasing.

| Input | Rows | Repeated rows after lowercasing | Layout |
| --- | ---: | ---: | --- |
| Sparse | 153 | 3 (2.0%) | Three selected records each get a single adjacent copy |
| Adjacent | 598 | 448 (74.9%) | Four consecutive records per text, except the 2 Mi-character text with two |

The first duplicate uses lowercase text. Each added copy receives a distinct ID and attachment so selecting the wrong representative is observable. The oracle takes the first input record for each lowercased text and preserves input order and every source field. It excludes the internal sequential Ray UID. Every export is compared with the oracle by SHA-256, line count and byte count. These cohorts exercise prescribed normalized duplicates and the shingle boundary. Broader paraphrase recall and effectiveness on production traffic require separate labeled workloads.

## Measurements

Each sample starts a child process, initializes a local four-logical-CPU Ray cluster, reads the same cohort from Parquet, runs BTS CPU MinHash with two union-find actors, consumes the filter, writes JSONL and shuts the cluster down. The parent measures until the process exits. Fixture generation, oracle construction and post-run validation fall outside the timing window. Ray uses one read block, character windows of 10, 128 permutations, a Jaccard threshold of 0.7, a 128 MiB object store and preserved row order. Although the driver passes `minhash_batch_size=256`, worker traces on this CPU path show one MinHash call of 153 or 598 rows. This layout deliberately places copies within reach of a per-batch cache.

The first round visits sparse then adjacent and runs main, bounded, reuse, both. The second round reverses cohort and implementation order. Reported throughput is the median of input rows divided by each full session's wall time. Sampled RSS sums the child and its descendants approximately every 50 ms, so shared pages can be counted more than once. Two sessions per cell show paired behavior and timing variation on this machine.

| Input | Implementation | Session 1 (s) | Session 2 (s) | Median input rows/s | Median MinHash (s) | Median session peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | Main | 17.925 | 15.479 | 9.21 | 10.59 | 2,615.8 |
| Sparse | Bounded (#1293) | 17.089 | 15.395 | 9.45 | 10.32 | 2,618.6 |
| Sparse | Reuse (#1302) | 15.880 | 15.044 | 9.90 | 9.76 | 2,613.1 |
| Sparse | Both | 15.693 | 15.401 | 9.84 | 9.77 | 2,618.0 |
| Adjacent | Main | 30.056 | 29.551 | 20.07 | 24.29 | 2,693.5 |
| Adjacent | Bounded (#1293) | 28.976 | 29.373 | 20.50 | 23.73 | 2,621.3 |
| Adjacent | Reuse (#1302) | 18.444 | 18.346 | 32.51 | 12.91 | 2,621.7 |
| Adjacent | Both | 18.719 | 18.668 | 31.99 | 13.16 | 2,623.1 |

For adjacent repeats, adding signature reuse to the bounded workspace raised median throughput from 20.50 to 31.99 input rows/s (+56.1%). The paired gains were 54.8% and 57.4%. The combination was 59.4% faster than main by median throughput and 1.6% slower than reuse alone. Median sampled peak RSS fell by 70.4 MiB relative to main on this cohort. The sparse comparison against the bounded workspace gave +8.90% and −0.04% over the two rounds. This run gives weak evidence for a consistent sparse-input throughput gain. Different read-block layouts and duplicate distances can change the fraction of matching texts presented to the same worker call.

All 16 exports matched the same 150 complete ordered rows byte for byte (9,435,862 bytes, SHA-256 `abe0a6847a30e0fb1b88325f45c1885acbadc54ac76e66227672dd648c925b9a`). The operator inputs, ordered oracle and reported medians were reconstructed independently from the recorded files. Five optional filter CPU timing messages were missing from the driver's captured stdout in round 2. The original Ray worker logs contained all five, each showing the full cohort row count. Each session recorded its filter-consumption time and output digest. [Per-session results](results.json)

At the combined revision plus the regression test (`557a4fc`), the 12 fold tests and the normalized-text band-message regression passed. The interaction test compares the ordered actor messages with full-matrix signatures and checks the fold workspace selected for a cache miss. [Interaction test](https://github.com/apex-mochen/data-juicer/blob/557a4fcd2bb2e82789db97427aa68a483bf3f5d2/tests/ops/deduplicator/test_ray_bts_minhash_fold.py#L46)

```bash
python -m pytest -q tests/ops/deduplicator/test_ray_bts_minhash_fold.py \
  tests/ops/deduplicator/test_ray_bts_minhash_deduplicator.py::RayBTSMinhashStorageTest::test_cpu_minhash_reuses_normalized_text_without_changing_band_messages
```

## Reproduce

The two PRs edit the same CPU signature path. The integration keeps the workspace limit on each cache miss. A cache hit reuses the signature while emitting band messages for the current record's UID and actor destinations. The integration commit has both PR heads as parents, and the following commit adds an independent band-message regression. A Git merge-tree check on the six MinHash PRs found four conflicting pairs among fifteen pairs at the pinned main revision. [Integration commit](https://github.com/apex-mochen/data-juicer/commit/236621f2ac8baf4a8f3ff1e0e0fb9f943e8c6741) · [Pairwise merge results](merge-matrix.json)

1. In a Python environment with the Data-Juicer Ray CPU dependencies installed, prepare the frozen multilingual Parquet fixture using the pinned wide-input recipe and mixed-length extension. The harness requires the file named `mixed-with-attachments.parquet` with SHA-256 `9896f3d2e85d290f8a81a7409c545bd6aa6cff41ca6a8cf116437805fc8e519d`. [Wide input recipe](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/README.md#replay-both-ray-cpu-minhash-changes-together) · [Mixed-length input recipe](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/README.md#compare-tile-limits-on-a-mixed-length-ray-fixture)
2. In a clone of the contributor fork, prepare the worktrees below. The reuse-only merge is reproducible by tree because Git assigns a new timestamp when the merge is recreated. Its expected tree is `cbca74adc85b942d40db39889ba16fe2683449d0`. The JSON records all four source trees and operator file digests. [Fork](https://github.com/apex-mochen/data-juicer) · [Pinned Ray driver](https://github.com/apex-mochen/data-juicer/blob/e2015987a7b96711db858c09a993ed41fea0d633/benchmarks/document_minhash/benchmark_ray_permutation.py)

```bash
git worktree add --detach ../dj-main be927387b2455e003ee7d5078485e34de81fbc0c
git worktree add --detach ../dj-bounded 3ff7cce41ed7969577ce838702f9c75ba2c4d7b5
git worktree add --detach ../dj-reuse be927387b2455e003ee7d5078485e34de81fbc0c
git -C ../dj-reuse merge --no-ff --no-edit b39d17350cfcc01b55be5947ec5b43c4558b5970
git -C ../dj-reuse rev-parse 'HEAD^{tree}'
git worktree add --detach ../dj-both 236621f2ac8baf4a8f3ff1e0e0fb9f943e8c6741
git worktree add --detach ../dj-driver e2015987a7b96711db858c09a993ed41fea0d633
```

3. From the directory containing this replay script, run the following with paths to the worktrees and fixture. The output directory must be new. If dependency directories need to be visible to child interpreters, add one `--extra-pythonpath PATH` per directory. Recorded versions were Python 3.12.14, Ray 2.60.1, PyArrow 26.0.1, Datasets 4.7.0, NumPy 2.2.6 and psutil 7.2.2 on Windows with an Intel Core i9-14900HX.

```bash
python benchmark_combined_shingles.py \
  --fixture /path/to/mixed-with-attachments.parquet \
  --driver-dir /path/to/dj-driver/benchmarks/document_minhash \
  --checkouts /path/to/dj-main /path/to/dj-bounded /path/to/dj-reuse /path/to/dj-both \
  --output ./replay --rounds 2
```

The replay writes each cohort's Parquet and ordered oracle, the full output and log from every session, and a checkpoint after each verified session. The completed JSON contains per-session timings, actor merge barriers, CPU batches and sampled RSS. The original local attempt stopped in the first session with a worker-side pandas import `MemoryError`. The reported matrix was restarted in a fresh output directory with the same parameters and includes only complete verified sessions.
