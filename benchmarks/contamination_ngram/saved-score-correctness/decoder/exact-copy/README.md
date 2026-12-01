# Use exact reference text to free up manual review slots

A reviewer with 319 slots starts with an n-gram ranking of suspected benchmark contamination. Some documents already have a complete, identical text in a named reference suite. This replay emits the first source file and line for each such match. It then fills all 319 review slots with the highest-ranked remaining rows. The input corpus and training decisions stay in their original files.

The input has 35,189 scored queries and 61,843 reference rows in four files. Full-text equality found 1,450 query rows with a witness, including 1,271 Chinese PAWS-X rows, 153 QQP rows and 26 GSM8K rows. All 1,450 were already eligible for review using either decoder. Domain counts use the text's recorded domain. The fixture deliberately assigns inserted copies the query's original ID.

| Allocation of the same 319 slots | Already have an exact witness | Need another form of evidence | Last overall rank selected |
| --- | ---: | ---: | ---: |
| Original pooled ranking | 118 | 201 | 319 |
| After routing full-text matches to a witness file | 0 | 319 | 468 |

The second queue contains 118 additional distinct candidates. Both archived-score decoders produced byte-identical witness and review files, even though their complete eligible rankings differ by 39 rows. Those rows have no full-text match. These figures measure how the review budget is allocated. Paraphrases, partial copies and other forms of overlap still need assessment. The replay contains no new human annotations or measurement of reviewer time.

## Reproduce

Run the [archived-score replay](../README.md#reproduce) first. Use its scored input, ordered reference splits and two ranked queues from the same decoder. The commands below use Bash at the root of the contributor fork and Python 3.11+ with PyArrow.

```bash
scripts=benchmarks/contamination_ngram/saved-score-correctness/decoder/exact-copy
for arm in default datasets; do
    python "$scripts/review_exact_copies.py" \
        --scores ./alias-check/after/scores.parquet \
        --references ./multisuite-review/reference-{0,1,2,3}.jsonl \
        --ranked "./decoder-check/${arm}-manifest-budget-35189.parquet" \
        --budget-queue "./decoder-check/${arm}-manifest-budget-319.parquet" \
        --budget 319 --output "./copy-check-$arm"
done

python "$scripts/verify_sqlite.py" --scores ./alias-check/after/scores.parquet \
    --references ./multisuite-review/reference-{0,1,2,3}.jsonl \
    --case datasets ./decoder-check/datasets-manifest-budget-35189.parquet \
                   ./decoder-check/datasets-manifest-budget-319.parquet ./copy-check-datasets \
    --case default ./decoder-check/default-manifest-budget-35189.parquet \
                  ./decoder-check/default-manifest-budget-319.parquet ./copy-check-default
```

The lookup compares decoded Unicode strings including case, punctuation and whitespace. Blank references are excluded. Multiple appearances of the same reference text resolve to the first file supplied on the command line and then the first line in that file. `witnesses.jsonl` contains query IDs, a zero-based file index, a one-based line number and the SHA-256 of the UTF-8 text. `review.jsonl` preserves the incoming rank of each remaining ID. Only manifests of aggregate results and digests are published. The replay loads the reference text into memory on this workload.

An independent SQLite implementation joins corpus and reference text with binary collation. It reconstructs every witness and queue entry and verifies the complete summary. [Recorded checks and input hashes](sqlite-verification.json)
