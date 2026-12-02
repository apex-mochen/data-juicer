# Review queue group routing across Arrow encodings

The audit writes synthetic scored records to Parquet and compares the public Data-Juicer queue builder with an independent reference that sorts every eligible occurrence in memory. The reference selects the winning source occurrence per reservation and applies the same physical-order tie break across shard retries. It does not use the production shortlist or its pruning rules. [Reference implementation at the revision used for this experiment](https://github.com/apex-mochen/data-juicer/tree/67417efd70bbc37eee6cfb637f52882630a7d6e1/benchmarks/contamination_ngram/review-reservations)

## What the audit covers

Each fixture has 423 occurrences in three shards with three physical row groups per shard. Group layouts include strings, large strings, differently ordered dictionaries, and a dictionary-encoded workload where four out of five source positions belong to one reserved group. Many of its best-scoring positions retry the same ID. Each layout runs once with signed and once with unsigned 64-bit counts, including extremes, adjacent extreme values and null counts. The four quota combinations request 2, 12, 31 or 81 groups. They include unused groups, unicode labels, group and suite reservations sharing the same name, NaN scores and thresholds adjacent to a floating-point boundary.

Each combination is checked by input position and by stable ID, with and without explanations. The check compares every exported payload field, schema metadata, output row order and every reported reservation coordinate against the full sort. It also covers empty source files and nonempty files without rejected rows. The published 180-seed suite then exercises the final implementation across varying shard layouts and float16/32/64 scores.

PyArrow 26.0.1 can round-trip null dictionary **indices**. Its Parquet writer rejects an actual null inside the dictionary **values**, so that case is exercised separately on in-memory Arrow arrays. A persisted dictionary originally using large strings reads back with ordinary string values, recorded in the result files. Non-dictionary large strings retain their type.

## Results

| Result on the ten fixtures | Baseline | Group routing |
|---|---:|---:|
| Queues with selected rows | 160 | 160 |
| Empty source or nonempty source with zero eligible rows | 10 | 10 |
| Fresh Python CLI processes among the runs | 5 | 5 |
| Selection reasons compared with full sort | 2,980 | 2,980 |
| Payload, metadata, order or reason mismatches | 0 | 0 |

The order and reason digest was `6cd9c329122e58b14ab84f2c3bb9f70394e02c6817418bdc6671b2c53593322e` on both revisions. [Baseline results](baseline.json) · [Group routing results](candidate.json)

The independent 180-seed corpus generated 18,207 source rows. All 440 default exports and 440 explained exports from candidate commit `b3e347dd5f273112a3ecd8ecc9702a2376d2a24c` matched the full-sort result, including 5,262 individual explanations. Its order digest matched the previously tested baseline. [180-seed results](candidate-180-seeds.json)

## Reproduce

Obtain the two oracle scripts from the pinned reference above. In a Data-Juicer environment with PyArrow, run the following in each code checkout. The first script resolves production code relative to the current checkout. Use a distinct output directory for each revision.

```bash
PYTHONPATH="$PWD" python "$AUDIT/check_group_routing.py" \
  --oracle-dir "$ORACLE" --work "$OUT/fixtures" --output "$OUT/group-routing.json"
PYTHONPATH="$PWD" python "$ORACLE/oracle.py" \
  --seeds 180 --check-explanations --output "$OUT/180-seeds.json"
```

These checks measure selection equivalence on constructed scored records. They do not measure throughput or corpus-level contamination recall.
