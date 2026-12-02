# Exact verification of MinHash collisions

This experimental branch builds on Data-Juicer [#1331](https://github.com/datajuicer/data-juicer/pull/1331). The standalone and UID operators accept an optional `verify_jaccard_threshold`. It confirms candidate edges with exact Jaccard over the same normalized shingles used by MinHash. It considers every earlier row that shares a band, so a rejected comparison with the first row cannot hide a later matching edge. Pairs already in the same component can be skipped.

The band-only path remains the default. The verified path projects the text column once using Arrow, retaining logical row order. It accepts identical raw strings directly and caches shingle sets for other collisions. The cache retains up to 32 MiB of estimated shingle objects, plus the active comparison and the candidate tables. Components can include rows linked through intermediates. Dense collision buckets can still generate quadratically many candidate pairs.

## Corpus replay

Both arms read the same 65,536 scored CC-News articles, with SHA-256 `639ea2d96628256e87edeecc42faf37b235df9b5539e18b819a641e9e95f8f60`. Both used 32 bands × 8 rows, 256 permutations, the lowest word-repetition score for representative selection, and eight CPU workers. The verified arm applied a 0.7 floor. The measured CLI session includes process startup, Parquet read, hashing, grouping, selection, export and shutdown. Both arms read the word-repetition scores from the input. Run order alternated within three pairs on one Windows host with Python 3.12.14.

| Metric | Band-only | Exact collision verification |
| --- | ---: | ---: |
| Median end-to-end rows/s | 2,072.93 | 1,892.24 |
| Median MinHash operator seconds | 25.092 | 28.104 |
| Median sampled peak process-tree RSS (MiB) | 2,538.21 | 2,526.63 |
| Retained articles | 54,643 | 55,629 |
| Component pair precision at 0.7 | 49.27% | 81.50% |
| Component pair recall at 0.7 | 99.905% | 99.898% |
| Exact pairs at 0.7 with both articles retained | 29 | 34 |
| Exact pairs at 0.8 with both articles retained | 0 | 0 |

Verification lowered median throughput by 8.7%. All verified runs checked 18,780 candidate pairs and joined 9,907 components. The verified output matched all 55,629 ordered representative IDs from the exact reference. The stricter edge criterion retained 986 more articles and left five additional exact pairs at the 0.7 floor. [Per-run times and hashes](results.json) [Reference comparison](reference.json)

The reference join defines precision and recall over all pairs in the predicted components. The numerator for both metrics counts same-component pairs that reach exact Jaccard 0.7. Precision divides by the number of pairs in predicted components. Recall divides by the 42,125 pairs found by the reference join. The metrics measure text overlap on this corpus.

## Reproduce

Prepare the scored Parquet using the [coverage replay](https://github.com/apex-mochen/data-juicer/tree/1d6f0902078413363f583363d8ac78cb48d3d974/benchmarks/document_minhash/quality-representative/ccnews/coverage-gate). Generate the exact pair list using the [reference join](https://github.com/apex-mochen/data-juicer/tree/1d6f0902078413363f583363d8ac78cb48d3d974/benchmarks/document_minhash/quality-representative/ccnews/exact-reference) on exactly the same input. With this branch checked out and Data-Juicer installed, run the following commands. The script verifies that each arm produces its same ordered IDs and byte-identical Parquet across runs. The reference check independently builds components using only collision edges in the exact pair list, ranks their representatives, and compares ordered IDs with the verified output.

```powershell
$root = (Get-Location).Path
$scripts = "$root/benchmarks/document_minhash/quality-representative/ccnews/verified-pipeline"
$audit = "E:/reference-checkout/benchmarks/document_minhash/quality-representative/ccnews/exact-reference"
$scored = "E:/ccnews-coverage-gate/scored.parquet"
$work = "E:/ccnews-verified"
$pairList = "E:/ccnews-exact/pairs.tsv"
New-Item -ItemType Directory -Force $work | Out-Null
$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python "$scripts/replay.py" $root $scored "$work/runs" --workers 8 --pairs 3
$env:PYTHONPATH = "$root;$audit"
python "$scripts/verify_reference.py" $scored $pairList "$work/runs" "$work/reference"
python tests/run.py --tag standalone --mode regression --test_dir tests/ops/deduplicator --pattern test_document_minhash_deduplicator.py
```

The repository's standalone runner passed 21 MinHash tests. Cases cover multi-row collisions, inclusive threshold boundaries, UID ordering, nested text paths, and normalization.

Codex implemented the prototype and ran the benchmarks and tests.
