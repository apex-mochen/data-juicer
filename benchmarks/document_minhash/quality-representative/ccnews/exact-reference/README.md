# Reference Jaccard join for CPU MinHash grouping

This audit uses 65,536 CC-News articles with the same document text and input order as the [score selection replay](../README.md). The exact reference uses five-token shingle sets from Data-Juicer's standalone space tokenizer with lowercasing. Space tokenization in this operator splits on literal spaces. Escaping backslashes, newlines, and carriage returns preserves those tokens in the reference input file.

The exact join orders shingles globally by increasing document frequency and uses length and prefix filters to identify possible matches. It verifies the threshold with integer intersection and union arithmetic. The prefix approach follows [Efficient Similarity Joins for Near Duplicate Detection](https://archives.iw3c2.org/www2008/papers/pdf/p131-xiaoA.pdf). This implementation uses standard prefix filtering without positional pruning. It matched exhaustive comparisons on 96 generated workloads and matched the operator shingle sets on 128 sampled corpus rows.

## Results

The reference found **42,125** pairs with Jaccard at least 0.7. It checked 65,189 prefix candidates. Parsing the input and compiling the shingle sets took 15.56 seconds, and the subsequent join took 0.48 seconds on this single Windows host. These timings exclude Python tokenization and MinHash, and are not a comparison of complete recipes. [Join receipt](join-results.json)

The MinHash comparison uses the same 256 permutations for all layouts and repartitions the saved signatures into bands. The MinHash code matches upstream `3ce7b12`. A direct collision pair shares at least one band. A same-component pair may be connected through other documents. Here pair recall is the fraction of exact-reference pairs placed in the same component. Component precision is the fraction of all pairs within a predicted component that pass the exact reference floor.

| Bands × rows | Unique direct collision candidates | Recall at 0.7 | Component precision at 0.7 | Pairs at 0.7 with both rows retained |
| --- | ---: | ---: | ---: | ---: |
| 64 × 4 | 228,594 | 100.00% | 5.61% | 0 |
| 32 × 8 | 53,319 | 99.91% | 49.27% | 26 |
| 16 × 16 | 29,459 | 71.92% | 97.45% | 1,128 |

The 32 × 8 layout is the configuration of the original CC-News experiments. In that layout, score-aware representative selection left 29 exact pairs in the retained corpus versus 26 under earliest-row selection. At Jaccard 0.8 both exports left zero such pairs. The direct collisions captured 41,755 of the 42,125 exact pairs at 0.7. Transitive grouping brought that count to 42,085.

## What edge verification changes

The offline comparison retained only direct collision edges that pass the exact 0.7 check, then rebuilt connected components. For the 32 × 8 layout this raises component precision from **49.27% to 81.50%**, with pair recall moving from **99.905% to 99.898%**. The largest component decreases from 270 to 172 articles. Components can still contain a weak pair linked by a chain of stronger edges. Even exact pair edges followed by connected components do not impose an all-pairs threshold within a component.

This is a graph comparison on a fixed corpus and fixed signatures. The edge-verification figures use the precomputed exact join and do not time a new verification operator. Jaccard here measures surface-text overlap. The audit does not include semantic or editorial-quality labels. [Full thresholds and graph counts](audit-results.json)

## Reproduce

Use the scored Parquet produced by the [coverage experiment](../coverage-gate/README.md) and the baseline/score-aware Parquet files from the [minimum-score recipe](../repetition-score/README.md). Generate the reference from exactly the same scored input. The audit expects the input to retain sequential row IDs.

```powershell
$root = "E:/replay/data-juicer"
$scripts = "E:/replay/benchmarks/document_minhash/quality-representative/ccnews/exact-reference"
$work = "E:/ccnews-exact"
$scored = "E:/ccnews-coverage-gate/scored.parquet"
$previous = "E:/ccnews-min-replay/run"
New-Item -ItemType Directory -Force $work | Out-Null
$env:PYTHONPATH = $root
g++ -O3 -std=c++17 -static "$scripts/join.cpp" -o "$work/exact-join.exe"
python "$scripts/prepare.py" test "$work/exact-join.exe" "$work/differential"
python "$scripts/prepare.py" prepare $scored "$work/production.txt"
& "$work/exact-join.exe" "$work/production.txt" "$work/pairs.tsv" 7 10
python "$scripts/audit.py" $scored "$work/pairs.tsv" "$work/audit" --baseline "$previous/baseline/output.parquet" --score-aware "$previous/1-cluster_min/output.parquet" --workers 8
```

The scored source SHA-256 is `639ea2d96628256e87edeecc42faf37b235df9b5539e18b819a641e9e95f8f60`. The run used the Windows GCC 16.2.0 build, Python 3.12.14, and the Data-Juicer package versions in the preceding replay. Codex executed the audit and consistency checks.
