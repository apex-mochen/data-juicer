# Route reserved review rows to their source groups

The review CLI selects 319 records from 35,189 scored inputs. With 97 configured source groups, the bounded routing implementation increased median throughput by 38.2% on partitioned input and 16.2% on interleaved input. The original three-source recipe measured −0.7%, with three of six pairs favoring each implementation.

| Input layout | Eligible groups present per batch | Baseline seconds, median [range] | Bounded routing seconds, median [range] | Input rows/s, baseline → bounded | Per-pair throughput change |
| --- | --- | --- | --- | --- | --- |
| Three source labels from the scoring fixture | 3 in all 36 batches | 0.885 [0.870–0.930] | 0.891 [0.879–0.925] | 39,769 → 39,473 | −5.85% to +4.70% |
| 96 simulated buckets, partitioned | 1 in all 96 batches | 1.356 [1.306–1.382] | 0.981 [0.972–1.029] | 25,948 → 35,864 | +33.15% to +42.15% |
| Same simulated buckets, interleaved | 96 in 34 batches, 95 in 2 | 1.064 [1.050–1.080] | 0.915 [0.909–0.923] | 33,080 → 38,447 | +15.04% to +17.03% |

### Inputs and correctness

All three layouts contain the same original IDs, text, provenance and nested scores. Their complete payloads have the same SHA-256 when sorted by ID and serialized as canonical JSON. The recipe reserves 48 places for each of the GSM8K, Chinese PAWS-X and QQP reference suites. The first layout also reserves 24 per source label derived from the original ID prefix. The two stress layouts reserve one place in each of 96 stable hash buckets plus one in an always-absent group. Bucket assignments simulate many quota groups and carry no semantic source information. The partitioned layout writes one Parquet row group per bucket (321–408 rows). The interleaved layout preserves the original row order (605–1,024 rows per batch). Timing comparisons pair implementations within each layout. Changes to physical order can change which record wins a tie.

A full-sort oracle ranked all 26,488 rows above 0.3 and independently identified the physical occurrence that earned each seat. All 42 CLI exports, including warmups, matched the expected 319 payloads, all suite scores, the complete queue order and each reason's kind, name, shard, row group and row offset. Within each layout the Parquet outputs were byte-identical across implementations. Three-source queues recorded 144 suite wins, 72 source wins and 152 global fills. Each hash-bucket layout recorded 144 suite wins, 96 group wins and 147 global fills. A record can win a seat in more than one reservation. All input IDs here are distinct. [Six paired rounds, shard receipts and queue fingerprints](results.json)

### Measurement and reproduction

Codex ran six measured pairs per layout on a Windows host with an Intel Core i9-14900HX, Python 3.12.14 and PyArrow 26.0.1. Each layout had one initial warmup pair. Every invocation started a new interpreter and included manifest verification, score scanning, payload lookup, writing the explained Parquet queue and process exit. Layout order rotated between rounds and implementation order alternated. Dataset preparation, manifest creation and independent verification ran outside timing. The filesystem cache was warm. These measurements cover the complete review CLI on pre-scored data. Semantic precision, recall and downstream model effects require separate labels or training experiments.

Generate the original four scored shards using the three-PR integration recipe and pass its `warm` directory as the first argument. The driver verifies all four original SHA-256 values. It imports the existing preparation, subprocess timer and full-sort oracle from the sibling `review-reservations` directory. The baseline checkout is `d78b89f427bbb5488658e3bffbfd8d2343f5d592`. The candidate commit is [b3e347dd](https://github.com/apex-mochen/data-juicer/commit/b3e347dd5f273112a3ecd8ecc9702a2376d2a24c). The normalized CLI source hashes for both checkouts are in the result files. [Original scoring fixture and reproduction procedure](https://github.com/apex-mochen/data-juicer/blob/94fc30252e4ca8457761943afde2a83a5820e89f/benchmarks/contamination_ngram/README.md#rehearse-the-exact-three-pr-scoring-and-review-stack) · [Shared benchmark and oracle](../review-reservations/)

```sh
python benchmark.py scoring-pair/warm baseline-checkout bounded-checkout work --pairs 6
```

### Isolating the effect of cutoff filtering

A diagnostic implementation groups only present labels and passes each group directly to the existing shortlist. The bounded implementation also applies group cutoffs before splitting survivors into individual shortlists. On two further alternating pairs, partition-only and bounded routing measured 35,288 and 36,152 rows/s on partitioned input (+2.4%), and 33,153 and 38,391 rows/s on interleaved input (+15.8%). Both interleaved pairs favored cutoff filtering. This short comparison isolates the implementation choice on these fixtures. All 12 diagnostic exports matched the same full-sort oracle. [Paired timings](partition-only-results.json) · [Diagnostic patch against the baseline](partition-only.patch)

```sh
git -C partition-only-checkout apply /path/to/partition-only.patch
python benchmark.py scoring-pair/warm partition-only-checkout bounded-checkout diagnostic-work --workloads partitioned interleaved --pairs 2
```

### What reached the reviewer

All three layouts drew from 1,450 queries whose complete text exactly matched one of the 61,843 reference rows. With the three original source labels, 92 of those queries reached the 319-place queue. Both hash-bucket recipes selected 78. The baseline and the optimized CLI selected the same IDs in the same order for each recipe. The difference across recipes illustrates the effect of the reservation policy. The reference check can establish whole-text copies. Assessing paraphrases and partial matches would require additional labels. [Exact-copy results and replay](exact-copy/README.md)

### Tests for retry order and bounded ranking

Ten Arrow fixtures exercise repeated IDs, skewed and missing groups, dictionary encodings, nulls and integer extremes. The baseline and the candidate each passed 170 checks against a full sort. A separate 180-seed check compared 880 queues, including 5,262 selection reasons. [Results and replay](correctness/README.md)

A stress case with monotonically increasing scores checks how many rows reach the Python group shortlist. For a one-seat group and a 2,048-row batch, the first prototype emitted all 2,048 candidates. The final implementation emitted one in each batch while preserving the baseline queue. [Candidate counts and prototype](score-ordered/README.md)
