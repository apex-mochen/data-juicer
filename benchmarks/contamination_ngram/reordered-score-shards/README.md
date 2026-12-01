# Review Parquet shards with reordered contamination scores

Data-Juicer’s strict and row-tolerant standalone scorers can write the n-gram count and overlap ratio in different Arrow struct orders. The benchmark prepares both layouts from the same four input shards and checks every decoded score, text field and provenance signature. Both preparations score 35,189 records and retain the same 8,701 IDs in order. The three reference suites are GSM8K, Chinese PAWS-X and QQP.

The review collection alternates strict and tolerant shards. It keeps the original record order and runs twice, once with each layout first. Baseline `fd5fbfb2` rejects both original collections. The baseline timing therefore includes reordering and rewriting the two incompatible shards before generating the manifest and review queue. Candidate `98fcd0c3` reads the original Parquet with `--union-payload-columns`. Both arms require score provenance, deduplicate by stable ID and reserve 64 of the 319 review places for GSM8K. An independent full sort checks every selected record in order.

| First shard | Baseline median | Candidate median | Baseline rows/s | Candidate rows/s | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 1.776 s | 1.752 s | 19,809 | 20,083 | +1.38% |
| Tolerant | 1.804 s | 1.728 s | 19,508 | 20,362 | +4.38% |

These medians cover four alternating baseline/candidate pairs per layout on one Windows machine. Timing includes the CLI processes for manifest creation and review, plus the rewrite when required. Input scoring and independent verification take place outside the timed interval. The strict-first gain is small, and one strict-first pair differed by less than a millisecond between arms.

All 16 queues matched the full sort on all 319 records. The SHA-256 of the ordered decoded records was `5ea8e6f42771d324b677979b3dd6046f523e524ded38a1575f0ccdee4d1d966f` in every run. Native review preserves the first shard’s score field order and discards layout-specific Hugging Face schema annotations during alignment, so physical Parquet hashes can differ. In each baseline run, normalizing 17,595 records read 6,942,609 bytes for the rewrite and wrote 3,687,505 bytes of intermediate Parquet. Native review eliminated that write. [Final revision, individual trials and input fingerprints](final-head-results.json)

An earlier revision, `3f4db49e`, measured +4.7% strict-first and +3.9% tolerant-first on three alternating pairs per layout. [Earlier measurements](results.json)

## Reproduce

Use Python 3.12, PyArrow 26.0.1 and the Data-Juicer CPU dependencies. Generate the 35,189-row, four-shard input once using the [suite-reservation fixture procedure](../README.md#allocate-review-slots-to-a-named-suite). The [source and deterministic mixture instructions](../../document_minhash/README.md) identify the public data. The fixture directory must contain `input-00.parquet` through `input-03.parquet` and the corresponding `reference-0.jsonl` through `reference-2.jsonl`. Check their SHA-256 values against the report before comparing independently prepared inputs.

From this directory, use a fresh directory for each output. The scorer’s CPU-only benchmark wrapper disables automatic dependency installation and skips unused model cleanup. Both timed review arms run the regular CLI.

```bash
git clone https://github.com/apex-mochen/data-juicer.git replay-source
git -C replay-source worktree add --detach ../scorer-checkout 08b33e1dae957bdd1c64b6d01e7f38e4431b8ea4
git -C replay-source worktree add --detach ../review-baseline fd5fbfb2eb5d0c1c5f0e89e40c3a606bd71603ba
git -C replay-source worktree add --detach ../review-candidate 98fcd0c348473758afc7f12c896a27fa1188c86d
python benchmark.py prepare --fixture ./suite-reservation-review --scorer ./scorer-checkout --output ./archives
python benchmark.py compare --archives ./archives --before ./review-baseline --after ./review-candidate --output ./comparison --pairs 4
```
