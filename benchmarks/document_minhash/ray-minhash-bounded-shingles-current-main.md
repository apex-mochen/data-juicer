# Bounded character MinHash on the merged Data-Juicer main revision

This experiment exercises the CPU path of the Ray BTS MinHash deduplicator after merging upstream main into PR #1293. A single group uses an 8 MiB permutation tile. Documents spanning multiple shingle groups use a 4 MiB tile and a bounded exact-digest table. Compare upstream main `be927387` with the merged patch `3ff7cce4`. [Upstream revision](https://github.com/datajuicer/data-juicer/commit/be927387b2455e003ee7d5078485e34de81fbc0c) · [Merged PR revision](https://github.com/apex-mochen/data-juicer/commit/3ff7cce41ed7969577ce838702f9c75ba2c4d7b5)

## Workload

The fixed input contains 1,362 records with texts ranging from 192 to 2,097,152 characters. English and Chinese material, seeded short and very long documents, and deliberate exact copies exercise different shingle-group sizes. Each input includes an attachment. A separate first-occurrence oracle reads the source Parquet in input order, retains the original full record for each distinct text and yields 1,303 records. This oracle checks the intended representatives on this fixture. Estimating precision and recall on near-duplicates would require a separately labeled corpus.

Each process starts a new local Ray cluster with four logical CPUs, two union-find actors, a 128 MiB object store and the default Parquet block splitting. The stable integer UID is prepared before timing. The operator uses character windows of 10, 128 permutations, a 0.7 Jaccard threshold and its CPU batch profiler. The HTML transform is disabled. Wall time includes process startup, Parquet reading, hashing, grouping, consuming the retained dataset, JSONL export and shutdown. Peak RSS is a sampled sum over the local process tree at approximately 50 ms intervals and can count shared pages more than once.

## Results

| Metric | Upstream main median [range] | Merged patch median [range] |
| --- | ---: | ---: |
| Full session (s) | 52.619 [52.583–54.379] | 52.358 [52.063–52.445] |
| MinHash stage (s) | 43.537 [43.470–45.224] | 43.349 [43.182–43.487] |
| Merge stage (s) | 0.015 [0.015–0.018] | 0.016 [0.015–0.017] |
| Retained dataset consumption (s) | 2.568 [2.550–2.874] | 2.555 [2.535–2.602] |
| Sampled process-tree peak RSS (MiB) | 2,915.2 [2,910.0–2,924.0] | 2,840.3 [2,821.0–2,903.0] |

Median input throughput was **25.88 to 26.01 rows/s (+0.50%)**, with 0.261 s less full-session time. The patch finished sooner in each of the three pairs. The baseline's full-session range spanned 1.80 s, so this single-host run offers limited evidence of a sustained throughput gain. The median sampled process-tree peak decreased by **74.9 MiB (2.57%)** and was lower in each pair. The RSS totals include the full Ray process tree.

Every completed arm produced the same 79,150,503-byte JSONL and matched all four fields, their row order and the selected representatives against the independently reconstructed oracle. Its SHA-256 is `d964e871b5394bbee51747d9d66437a1656faeb489be1e5e0cdb1553f5e7568a`. A separate earlier attempt aborted on the baseline when NumPy could not allocate an 8 MiB array under host memory pressure. That incomplete attempt is excluded from the paired results. [Per-run timings, sampled peaks and output digests](results-ray-minhash-bounded-shingles-main-integration.json)

## Reproduce

Generate the wide 1,159-row fixture and its first-occurrence export, then use the mixed-length preparation recipe to create `mixed-shingle-fixture`. The source Parquet's SHA-256 must be `9896f3d2e85d290f8a81a7409c545bd6aa6cff41ca6a8cf116437805fc8e519d`. [Wide fixture recipe](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/README.md#replay-both-ray-cpu-minhash-changes-together) · [Mixed-length fixture generator](https://github.com/apex-mochen/data-juicer/blob/81b1d610dab2d6197af43d1d1ab241c4a8f288d3/benchmarks/document_minhash/make_mixed_shingle_fixture.py)

Run the command below from the benchmark checkout at `e2015987` with the two Data-Juicer source checkouts at the revisions above. Install the Data-Juicer CPU dependencies for both checkouts in the worker environment. The recorded sessions used Windows, Python 3.12.14, Ray 2.60.1, PyArrow 26.0.1, NumPy 2.2.6, Datasets 4.7.0 and psutil 7.2.2. [Pinned benchmark driver](https://github.com/apex-mochen/data-juicer/blob/e2015987a7b96711db858c09a993ed41fea0d633/benchmarks/document_minhash/benchmark_ray_permutation.py)

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../data-juicer-main --after ../data-juicer-1293-merged \
  --input mixed-shingle-fixture/mixed-with-attachments.parquet \
  --expected-export mixed-shingle-fixture/mixed-expected.jsonl \
  --output ray-1293-current-main --object-store-mib 128 \
  --pairs 3 --profile-cpu-batches
```
