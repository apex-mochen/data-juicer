# Exact-reference coverage in the 319-row review queues

All 35,189 distinct query IDs had exactly the same full text in each measured layout and in the archived corpus. The four archived reference files and the three scoring-suite files have different physical hashes. Reading both sets gave an identical multiset of 61,843 strings, including repeat counts. There were 60,761 distinct nonblank reference texts. Across the queries, 1,450 IDs exactly matched a nonblank reference text and 33,739 did not. The audit recomputed these labels by full Unicode string equality, without case or whitespace normalization, and verified each archived witness against its original file and line number. [Original witness replay and pinned inputs](https://github.com/apex-mochen/data-juicer/blob/a0ee960de296989a17bc39b45c5ce90329444251/benchmarks/contamination_ngram/saved-score-correctness/decoder/exact-copy/README.md) · [Three-suite scoring replay](https://github.com/apex-mochen/data-juicer/blob/94fc30252e4ca8457761943afde2a83a5820e89f/benchmarks/contamination_ngram/benchmark_exact_contamination_integration.py)

| Review allocation and layout | Exact / 319 selected | Exact recall (out of 1,450) | Exact precision | Other selections / 33,739 |
|---|---:|---:|---:|---:|
| Three source groups | 92 | 6.34% | 28.84% | 227 / 33,739 (0.673%) |
| Partitioned hash buckets | 78 | 5.38% | 24.45% | 241 / 33,739 (0.714%) |
| Interleaved hash buckets | 78 | 5.38% | 24.45% | 241 / 33,739 (0.714%) |

Each row applies to both CLI versions. The audit reopened every warmup and measured export (42 files) and verified all IDs, texts, ordering and queue file digests against the benchmark receipt. The two bucket layouts shared 318 selected IDs. The source policy and either bucket policy shared 302. The source case reserves 24 slots for each of three source labels. Each bucket case reserves one slot per label for 96 hash buckets and an absent label. All three cases reserve 48 slots per scoring suite. The different policies select different queues even at the same total budget.

These labels identify whole-text reproduction within the specified references. Partial quotes, paraphrases, semantic leakage, severity and reviewer decisions were not labelled. Use the last column only as the selection rate among texts without a whole-text match. The fixture includes deliberately inserted copies with their pre-existing query IDs.

## Reproduce

Run the two linked fixture recipes and the group-routing benchmark, then use the archived score file, archived witness output, four-file reference directory, three-file scoring reference directory and completed benchmark output directory in this order.

```sh
python exact_queue_audit.py ./alias-check/after/scores.parquet ./copy-check-default/witnesses.jsonl \
    ./multisuite-review ./three-suite-inputs ./bounded-routing-runs ./exact-results.json
```

The JSON records logical and physical SHA-256 digests, counts, denominators and per-layout rates. Raw texts and individual labels are excluded.
