# Where CPU MinHash signature reuse stops helping

Data-Juicer's Ray BTS CPU MinHash implementation stores normalized strings and their signatures for the lifetime of one `calc_minhash` call. This replay moves the same duplicate records across actual call boundaries. It compares upstream main `be92738` with the same main plus the #1302 revision `e4ed0e9`, including its buffer-lifetime change. [Upstream main](https://github.com/datajuicer/data-juicer/commit/be927387b2455e003ee7d5078485e34de81fbc0c) · [Signature reuse](https://github.com/datajuicer/data-juicer/pull/1302)

## Inputs and execution

The fixed input contains 48 grouped documents from each of QQP, GSM8K and Chinese PAWS-X. Four copies of each document have distinct IDs and attachments. One copy uses the lowercase text. All 576 rows, including their stable internal UIDs, remain byte-identical as a multiset across layouts. Sorting grouped documents by UTF-8 byte length and alternating their placement balances the amount of text hashed per shard. The input includes 5.25 MB of text across the four shards. Each layout uses four 144-row Parquet files.

| Layout | Occurrences of a document in one shard | Distinct documents per shard | Available repeated occurrences per 576 inputs |
| --- | ---: | ---: | ---: |
| Four together | 4 | 36 | 432 (75%) |
| Two together | 2 | 72 | 288 (50%) |
| One per shard | 1 | 144 | 0 (0%) |

The application reads each Parquet file into a separate Ray Dataset and takes their ordered union. The worker UID sequences must match the four physical shards exactly. One preliminary directory read with `override_num_blocks=4` yielded a *single* 576-row MinHash call with Ray's default Parquet V2 reader. That observation prompted the explicit per-file reads. The preliminary single-call sessions and earlier #1302 revision are excluded from the comparison.

Each timed session launches a fresh Python process and local Ray cluster, reads the Parquet files, computes MinHash, merges two union-find actors, consumes filtering, writes every retained field to JSONL and shuts down. Both arms use four logical CPUs, a 128 MiB object store, preserved row order, a character window of 10, 128 permutations and a Jaccard threshold of 0.7. File generation and post-exit verification fall outside the timed region. The first round runs main then candidate for each layout. The second reverses both layout and implementation order. RSS is the maximum sampled sum across the process tree, including shared pages, at approximately 50 ms intervals.

The two timed rounds trace UID membership after each actual hashing call. Six separate diagnostic sessions wrap the tokenizer to count its actual invocations. The control tokenizes each row. A successful exact-key lookup in the candidate skips tokenization, so rows minus observed tokenizer calls gives the realized hit count. Diagnostic timings are excluded from throughput comparisons. Source-file checksums, per-session output digests, call durations and ordered UID fingerprints are in the [raw results](results.json).

## Results

| Copies per worker call | Observed cache hits per 576 rows | Main → reuse, median rows/s | Paired throughput change, rounds 1 / 2 | Main → reuse, median MinHash (s) | Main → reuse, median sampled peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 432 | 48.24 → 56.75 | +17.71% / +17.59% | 6.49 → 4.58 | 3,671.2 → 3,633.5 |
| 2 | 288 | 48.67 → 53.20 | +8.80% / +9.79% | 6.33 → 5.33 | 3,609.8 → 3,627.8 |
| 1 | 0 | 47.09 → 48.61 | +5.00% / +1.50% | 6.52 → 6.36 | 3,585.7 → 3,641.7 |

Across the two rounds, the median-throughput gain fell from **17.65% to 9.29%** when half the copies moved to a different call. The fully dispersed layout still contained all 432 global duplicates, but it offered zero repeated keys within any call. The observed 3.22% median-throughput difference in that layout includes the patch's buffer-lifetime change and session variability. No hashing work was skipped there. These three points locate the cache boundary at the worker call. They cannot determine a universal duplicate percentage at which wall-clock speed changes sign.

Every timed and diagnostic session exported 144 ordered representatives with the original IDs and attachments, totaling 6,061,453 bytes (SHA-256 `a7beb30bd8fe243fb9855e93eff51fbe637030d27fed77bd67725f46fe5b8ac4`). The 12 timed sessions each issued exactly four MinHash calls on four worker processes. The paired order controls for launch order, while the two pairs per layout and single workstation limit precision. The peak-RSS changes went in both directions across layouts.

## Reproduce

The updated PR also releases temporary shingles after each cache miss and releases the signature cache before actor dispatch. A separate probe compares reachability at the same points in the old and new implementations and checks the routed bands and UIDs. [Object lifetimes and routing regression](lifetime/README.md)

Build the fixed source Parquet using the wide-input and mixed-length fixture recipes at the linked revision. The input fingerprint is `9896f3d2e85d290f8a81a7409c545bd6aa6cff41ca6a8cf116437805fc8e519d`. Use the project dependencies, Python 3.12.14, Ray 2.60.1 and PyArrow 26.0.1 to reproduce the recorded file encodings and execution setup. The recorded host was Windows 11 with an Intel Core i9-14900HX. [Wide-input recipe](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/README.md#replay-both-ray-cpu-minhash-changes-together) · [Mixed-length fixture](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/README.md#compare-tile-limits-on-a-mixed-length-ray-fixture)

In a clone containing the contributor's PR revision and upstream main, create the two worktrees. The candidate merge commit hash depends on the local timestamp. The recorded candidate tree is `988ef86ca9497df83e1da95b42041db5d6cf4e6e`.

```bash
git worktree add --detach ../dj-main be927387b2455e003ee7d5078485e34de81fbc0c
git worktree add --detach ../dj-reuse be927387b2455e003ee7d5078485e34de81fbc0c
git -C ../dj-reuse merge --no-ff --no-edit e4ed0e9e9c9b88ce9c39c1ca165567521c198074
git -C ../dj-reuse rev-parse 'HEAD^{tree}'
python benchmark_locality.py run --main ../dj-main --reuse ../dj-reuse \
  --fixture /path/to/mixed-with-attachments.parquet --output ./locality-replay --rounds 2
python verify_locality.py ./locality-replay
```

Use a new output directory. Pass optional repeated `--extra-pythonpath PATH` arguments when the worker environment needs external dependency directories.
