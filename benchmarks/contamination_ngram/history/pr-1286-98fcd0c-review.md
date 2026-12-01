## Summary

Use one human-review budget across independently scored Parquet shards. The queue ranks rejected records in a deterministic order, with optional reservations by suite or group and one slot per stable ID. Score manifests pin the input shards and scoring settings. The optional evidence command reranks by overlap with one reference document, records that reference line, and publishes only after the pooled-score boundary certifies the result.

## Review the current patch

1. **Scoring and export.** `BenchmarkContaminationFilter` records a scoring fingerprint. Standalone and Ray exports can retain only the fields needed by reviewers, alongside the complete score struct.
2. **Queue construction.** `contamination_review.py` validates the inputs, ranks candidates under one budget, and reads the selected payload in queue order. The plain queue supports suite and group reservations.
3. **Evidence and publication.** `contamination_reference_evidence.py` verifies exact pooled counts and scores, locates the best reference line, checks the ranking boundary, and rechecks the input versions. A rejected certificate keeps the previous output. The certified mode uses one global budget.

```bash
PYTHONPATH=. python tests/run.py --tag standalone --mode regression \
  --test_dir tests/tools --pattern test_contamination_review.py
```

Codex ran all 38 review tests at `98fcd0c3` with Datasets 4.8.4 through the standalone unittest runner and again with Datasets 4.7.0 through pytest. Coverage includes strict/tolerant field ordering, archived scores, ranking ties, conflicting provenance and failed certificates. [Usage examples](https://github.com/apex-mochen/data-juicer/blob/98fcd0c348473758afc7f12c896a27fa1188c86d/tools/postprocess/README.md#build-one-contamination-review-queue-from-independently-scored-shards)

## Archived scores and integration review

Strict and row-tolerant scoring can emit the same per-suite values in different Arrow field orders. With `--union-payload-columns`, manifest review and certified reference review align these structs by field name. On 35,189 scored records, four alternating pairs per layout compared direct manifest-to-queue review with normalizing the shards first. Median throughput rose from 19,809 to 20,083 rows/s (+1.38%) with a strict first shard and from 19,508 to 20,362 rows/s (+4.38%) with a tolerant first shard. Each direct run avoided writing 3,687,505 bytes of intermediate Parquet. All 16 outputs matched the independent full sort on all 319 complete records in order. Input scoring was outside the timer. [Reproduction](https://github.com/apex-mochen/data-juicer/blob/22674fe9f5d061b0303a9e64b20c1cc75db3ba1e/benchmarks/contamination_ngram/reordered-score-shards/README.md) · [Individual trials](https://github.com/apex-mochen/data-juicer/blob/22674fe9f5d061b0303a9e64b20c1cc75db3ba1e/benchmarks/contamination_ngram/reordered-score-shards/final-head-results.json)

A multi-suite job can inherit an Arrow JSON statistics column from an earlier operator. Its scored Parquet was valid, but the external review tool rejected it before ranking. Manifests, queue selection, and reference verification now read those stored scores directly and preserve each selected row’s complete JSON statistics. The tool checks score provenance across rows and enforces one score storage type per queue.

Across four alternating pairs on 35,189 archived rows, median throughput from process launch through manifest and queue output rose from 26,995 to 29,086 rows/s compared with importing the same shards into typed Parquet first. Direct review avoided 8,104,415 bytes of intermediate Parquet per run. All eight outputs matched the independent full sort on all 319 complete records. [Reproduction and trial data](https://github.com/apex-mochen/data-juicer/blob/7e2b5a73d81d1eb308eeeef5e5e57df8679d260b/benchmarks/contamination_ngram/README.md#review-archived-arrow-json-scores-directly)

I tested a merge of #1279, #1286 and #1277 on `be92738`. Across three cold/warm pairs, the 35,189 scored records, 8,701 retained records and 319 ranked records were byte-identical across all six runs. The combined checkout resolves the overlapping scoring hooks and tests and is available if you prefer to review the changes in that order. I can take responsibility for reproducing issues and maintaining the regression fixtures for this scoring-to-review workflow. Would that scope and landing order work for the team? [Combined checkout](https://github.com/apex-mochen/data-juicer/tree/08b33e1dae957bdd1c64b6d01e7f38e4431b8ea4) · [Integration replay](https://github.com/apex-mochen/data-juicer/blob/7e2b5a73d81d1eb308eeeef5e5e57df8679d260b/benchmarks/contamination_ngram/README.md#rehearse-the-exact-three-pr-scoring-and-review-stack)

## Current benchmark

Five paired CLI runs on 35,189 scored rows with 16 KiB attachments reduced median review time from 3.508 s to 3.336 s and peak sampled process-tree RSS from 577 MiB to 241 MiB. The narrow control stayed near 2.65 s and 231 MiB. All 20 certified 319-row queues matched their controls in row order, payload, scores, and proof metadata. This comparison begins with scored shards. [Commands and raw results](https://github.com/apex-mochen/data-juicer/blob/6fefd8554be52fd6968a34f97c35448657701bab/benchmarks/contamination_ngram/README.md#load-wide-review-fields-after-certification)

<details>
<summary>Implementation history and earlier benchmark runs</summary>

## Cold exact-reference screening

The PR now uses bounded NumPy batches to screen reference windows and confirms every surviving candidate against the full Unicode n-gram. Exact matches, source lines, receipt validation and tail certification keep their existing semantics. The standalone runner passed 29 review regressions, including forced fingerprint collisions and windows spanning reference boundaries.

Across three paired fresh CLI runs on the exact PR revisions, the 35,189-row input went from 3.634 s to 2.620 s, and the 1,137,308-row input went from 3.656 s to 2.714 s. Maximum sampled process-tree RSS changed from 279 to 284 MiB and from 457 to 465 MiB, respectively. All 12 certified 319-row outputs matched in scores, order and evidence. [Reproduction and both timing replays](https://github.com/apex-mochen/data-juicer/blob/ce318fa987dd73a3a4d85850d68c687483cc397d/benchmarks/contamination_ngram/README.md#screen-cold-reference-scans-in-bounded-batches)

### Exact evidence reuse for normalized candidates

The PR now computes one exact result per normalized text, maps it back to each original candidate position, and discards temporary candidate n-gram sets while building the compact postings. Across five paired fresh CLI runs on the exact PR revisions, the 1,137,308-row input went from 2.715 s to 2.162 s, with maximum sampled process-tree RSS falling from 465 to 339 MiB. The 35,189-row input stayed at approximately 2.65 s while RSS fell from 285 to 231 MiB. All 20 certified 319-row outputs matched in order, scores and evidence. The standalone runner passed 30 tests. [Reproduction and raw paired timings](https://github.com/apex-mochen/data-juicer/blob/1d031ac31734355f17675c22edfd37f565f0c7d7/benchmarks/contamination_ngram/README.md#reuse-evidence-for-identical-normalized-candidate-text)

### Load wide payload fields after certification

The reviewer certifies the shortlist using text and scoring fields, then materializes deferred fields for the final ranked rows. Dictionary-encoded fields retain their existing dictionaries. A rejected certificate skips the deferred reads. Source versions are rechecked before publication.

In five alternating pairs on 35,189 scored rows with seeded 16 KiB attachments, median CLI time fell from 3.508 s to 3.336 s and maximum sampled process-tree RSS fell from 577 MiB to 241 MiB. The narrow control stayed near 2.65 s and 231 MiB. All 20 certified 319-row outputs matched their controls in field values, row order, and certificate metadata. The standalone runner passed 31 review regressions. [Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/blob/6fefd8554be52fd6968a34f97c35448657701bab/benchmarks/contamination_ngram/README.md#load-wide-review-fields-after-certification)

## Review order and CI coverage

The cumulative changes can be reviewed in four passes. [Ranking and score provenance](https://github.com/apex-mochen/data-juicer/compare/0bb1066...7d3ef61) covers the initial queue and matching scoring signatures. [Typed export, shortlist selection and shard snapshots](https://github.com/apex-mochen/data-juicer/compare/7d3ef61...2f297a4) adds the standalone export and scalable queue paths. [Ray export projection and multi-job queues](https://github.com/apex-mochen/data-juicer/compare/2f297a4...3454de9) extends the same review path to Ray and cohort reservations. [Reference evidence and certification](https://github.com/apex-mochen/data-juicer/compare/3454de9...0106807) adds the evidence CLI and its regression tests.

The native standalone runner passed 27 review tests and 3 direct provenance tests locally. The evidence tests call the public CLI so discovery under `tests/` exercises the same entry point as a real review. The partial-test selector recognizes the provenance test and maps this diff to seven focused files, including the standard config tests. The upstream GPU workflows still require `Testing` approval.


The [current integration replay](https://github.com/apex-mochen/data-juicer/tree/fa5a96c4439eabb87a13de2d39e40479e2eb91ee/benchmarks/contamination_ngram#rehearse-the-current-scoring-and-review-stack) pins the current heads of #1277, #1279, #1286, #1289 and #1290. It records five pairwise conflicts and the tested resolutions. On 35,189 scored rows, the standalone and Ray review outputs match including the Arrow schema and reference certificate. A joint review of both manifests recovered the same 319 ordered records from 70,378 scored rows. The three-suite cold, warm and mixed-reference cases are also recorded.

The [verified retry follow-on](https://github.com/apex-mochen/data-juicer/compare/0106807...38ce63b) uses SHA-256-verified identical manifests to rank each repeated shard once under stable-ID review. On 64 copies of four native score shards, the 319-row queue median was 4.831 s before and 1.371 s after. For reference-bound evidence the median was 8.208 s before and 3.737 s after, with identical ordered records and certification metadata. A replaced retry was rejected in both workflows and left the previous queue intact. [Reproduction and raw results](https://github.com/apex-mochen/data-juicer/tree/ee695bfc86213d25023d6350a680aa885568e5d3/benchmarks/contamination_ngram#skip-ranking-byte-identical-verified-retries)

The [score schema compatibility follow-on](https://github.com/apex-mochen/data-juicer/compare/0106807...2ee3728) lets the union reader align legacy nested score fields by name. This addresses archived standalone and Ray outputs whose provenance fields were emitted in opposite order. Strict review of the original 70,378 scored rows returned the same 319 records with identical schema and certificate as the manual Arrow rewrite path. Median wall time was 3.343 s with direct review and 3.816 s with verification, rewrite and review. [Reproduction and raw results](https://github.com/apex-mochen/data-juicer/tree/800346ebfc9bf36354d2e0f143a2d1ed4f8132a2/benchmarks/contamination_ngram#read-legacy-score-structs-in-their-stored-field-order)

## Bounded ranking for sparse retry IDs

For a batch with `d` repeated rows, the first `budget + d` rows in the existing total order contain the best `budget` distinct IDs when that many exist. Select that prefix when it fits within one eighth of the batch. Other batches use the existing full sort. The score, integer count and physical-position tie break are preserved.

Five paired fresh CLI runs on 1,137,308 rows with 11,260 injected retries reduced the single-batch median from 1.583 s to 1.448 s, including receipt verification and Parquet publication. Throughput rose from 718,322 to 785,241 rows/s. The 32,768-row batches on the same input still finished faster overall and used about 422 MiB of sampled peak RSS versus 1,422 MiB for the single batch. The default, 32,768-row and dense-retry cases differed from their control medians by at most 1.5%. All 40 outputs matched their control queues in all 319 rows and schema metadata.

The native standalone runner passed 28 review tests. The focused review and provenance run passed 31 tests. [Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/blob/e87a73cb6a47d55d96e40a66e3f22f67b80ed80d/benchmarks/contamination_ngram/README.md#bound-distinct-id-ranking-when-retries-are-sparse)

## Certify the evidence queue directly from score manifests

The evidence command now accepts the ordered score manifests directly. It reads one bounded pooled shortlist, scans the reference once, and finds the first prefix whose pooled boundary certifies the final rerank. It publishes atomically after verification and leaves an existing queue in place when the supplied window is too small.

Three paired runs compared the two-command path and the combined path with the same manifests, reference and candidate ceilings. Both produced the same ordered 319 rows and reference evidence, and both matched the prior full-rerank oracle.

| Workload | Candidate ceiling | Certified prefix | Two-command median | Combined median |
| --- | ---: | ---: | ---: | ---: |
| PAWS-X holdout | 638 | 355 | 1.883 s | 0.979 s |
| Mixed 35,189 rows | 2,552 | 1,642 | 4.152 s | 3.233 s |

Wall time includes reading the signed manifests through writing the queue and excludes prior scoring. A separate run confirmed that the mixed workload with a 638-row ceiling fails certification and preserves the old output. The exact PR checkout passed 27 review tests and the local Ray integration passed 32 focused tests. [Commands, manifests and per-run results](https://github.com/apex-mochen/data-juicer/blob/5d8ad06248c2949e09b790e7d94cea3ca03baf8d/benchmarks/contamination_ngram/README.md#certify-a-review-directly-from-score-manifests)

The [cohort evidence follow-on](https://github.com/apex-mochen/data-juicer/compare/0106807...061f7b5) is based on the current PR head. It keeps independent queue budgets while verifying multiple scored manifest cohorts in one CLI. On 35,189 native scored rows, four queues of 319 records took 14.192 s with separate invocations and 6.154 s with one reference scan. Peak process-tree RSS was 215.0 MiB and 386.6 MiB respectively. All queues matched the independent reference evidence pass. A bad checksum in the fourth cohort prevented publication of the entire batch. The native test runner passed 33 tests on this branch. [Replay and raw results](https://github.com/apex-mochen/data-juicer/tree/20c9c28dd51c0f5bed5bb6d4a59ff655614/benchmarks/contamination_ngram#review-scored-manifest-cohorts-in-one-command)

The [reference-binding follow-on](https://github.com/apex-mochen/data-juicer/compare/061f7b5...adcb845) verifies the original reference bytes and evidence settings against every scored row, including rows outside the shortlist. A regression shows that a changed reference could otherwise pass candidate and boundary checks while admitting an unscored winner. On 35,189 freshly scored rows, the four-cohort paired median was 6.144 s before the additional check and 6.279 s with it. All queues matched for the original reference. [Scoring recipe, raw timings, and rejected reference case](https://github.com/apex-mochen/data-juicer/tree/a22687d30817e14136adc2030d6688c380ac9fe1/benchmarks/contamination_ngram#verify-the-reference-behind-an-evidence-certificate)

## Add best-reference evidence and verify the reranking cutoff

The optional evidence step verifies the shortlist's pooled scores against the supplied JSONL reference and adds one-document overlap and a one-based reference line. It keeps only the shortlist's n-grams in memory while streaming the reference corpus. `--budget` reranks the supplied rows, and `--certify-tail` treats the extra final pooled row as the upper bound for excluded rows. When the bound can still outrank the reranked cutoff, the command keeps the previous output.

In the [PAWS-X](https://aclanthology.org/D19-1382/) held-out replay, the 638-row window certified the same ordered top 319 as a full pass. Compared with pooled ranking, best-reference ranking changed the 319 reviewed records from 15 to 1 annotated negative, 221 to 217 annotated positives, and 83 to 101 injected copies. Pair labels are proxies for the pooled reference setting. Median review wall time was 0.905 s for pooled ranking and 1.914 s with evidence.

On the 35,189-row mixed workload, the certificate rejected 638 and 1,276 rows and passed at 2,552. Its output matched the full pass over all 26,793 eligible rows in order. The successful attempt took 4.36 s. The three attempts took 12.04 s in total, compared with 10.75 s for one full evidence pass.

The PR checkout passed 26 review tests and the Ray integration passed 31 focused tests. [Reproduction, counts and per-run measurements](https://github.com/apex-mochen/data-juicer/blob/758639e3cc6602631f7a0326f10c8c69e1714a1f/benchmarks/contamination_ngram/README.md#trace-contamination-scores-to-individual-reference-documents)

## Reserve slots by record group

`--group-key language --reserve-group zh 80` reserves eligible candidates by an existing top-level string column. Group and benchmark-suite reservations can share a budget, and remaining slots fill from the global rank. Selection supports stable-ID deduplication and reads the group value even when it is omitted from the output projection.

I replayed 3,817 held-out rows across four signed Ray scoring jobs using [PAWS-X](https://aclanthology.org/D19-1382/) and 160 injected copies. The two filter thresholds each reproduced the same global 319-record queue. On the same scores, reserving 80 Chinese seats moved Chinese representation from 17 to 80 and Chinese annotated positives from 8 to 39. English annotated positives moved from 213 to 159, injected copies from 83 to 106, and annotated negatives stayed at 15. This measures the coverage trade-off under a fixed budget. At the calibrated threshold, median review CLI time was 0.946 s globally and 0.952 s with the reservation.

The PR checkout passed 25 review tests, and the Ray integration passed 30 focused tests. [Reproduction, validation protocol and raw counts](https://github.com/apex-mochen/data-juicer/blob/37d69083edae18566abec4ed2f82d7662d9b62ee/benchmarks/contamination_ngram/README.md#calibrate-on-labeled-english-and-chinese-pairs)

## Verify multiple scoring jobs under one budget

Pass the job manifests to `--shard-manifest` in job order. The reviewer verifies and processes each manifest's scored files in order, maintains one global budget, and rejects duplicate shard paths. The regression checks tie ordering across two manifests and verifies that an invalid replay preserves the previous queue.

Using the Ray writer from #1289, I scored 35,189 rows in four jobs and verified the same 319 ordered review records against direct file inputs. When a retry of the second job failed after writing 512 rows, the four manifests still reproduced the previous ordered queue. Both the new and saved manifests reproduced it again after a successful retry. The PR checkout passed 24 review tests. [Four-job replay and failure injection](https://github.com/apex-mochen/data-juicer/blob/50b315e34308f050349e1e55ea6f9e875143399a/benchmarks/contamination_ngram/README.md#publish-a-complete-ray-score-generation)

## Ray score export projection

The Ray filter writer now honors `stats_export_columns`. With `[id, text]`, it writes those fields and the complete signed stats struct. Filtering and retained-data export still use the full scored dataset. The regression test exercises native Ray JSON export, verifies that the rejected row appears in the scored output, and checks that the retained row keeps its original payload.

I combined this head with the Ray Parquet writer in #1289 and repeated the full run three times per mode. Both arms read the same 35,189 mixed-language records with seeded 16 KiB binary payloads, build the same reference index, write scored and retained Parquet, shut down Ray, and create the strict 319-record review queue.

| Scored columns | Scored Parquet | Median end-to-end | Median throughput |
| --- | ---: | ---: | ---: |
| All | 581,870,252 bytes | 23.615 s | 1,490.1 rows/s |
| ID, text, and stats | 5,072,854 bytes | 23.005 s | 1,529.6 rows/s |

The 99.13% byte reduction is the main result. Median throughput rose 2.65% on local storage. Each arm reproduced the full ordered scored stats, 8,396 complete retained records, and the same ordered review queue. The retained-data branch still evaluates scoring separately, and sampled peak RSS was similar between modes.

The PR head passed 38 focused standalone and review tests plus one Ray JSON regression. The integration passed two Ray writer regressions. The CPU-only test harness stubbed GPU model cleanup. [Reproduction command and measured runs](https://github.com/apex-mochen/data-juicer/blob/83f5d0d2c6cbd34f68e7affd8a7f6f1631248634/benchmarks/contamination_ngram/README.md#project-scored-ray-parquet-before-review)

The [public CLI replay](https://github.com/apex-mochen/data-juicer/tree/d5ba3026ee6f0e224e2667f75de51c8f6450afa5/benchmarks/contamination_ngram#verify-retained-ray-parquet-through-the-public-cli) verifies all 35,189 signed scores and the same ordered 319-record queue through both standalone and Ray. It also exposed generated stats in the retained Ray training export. The independent exporter correction is in #1290.

## Pin the scored batch for repeatable review

`--write-shard-manifest` records the ordered exports from the expected scoring jobs, their row counts, and SHA-256 digests. `--shard-manifest` checks those files before ranking. Relative paths allow a run to move with its exports. Validation failures preserve any existing review queue.

A native four-job replay scored **35,189 records** and retained 8,701. Direct and manifest review selected the same **319 ordered records** in all three pairs at both tested scales. With four shards, median review time was **0.963 s direct and 0.965 s with verification**. With 64 shards and 563,024 rows simulating overlapping retries, it was **1.152 s and 1.357 s**. Manifest creation took 0.908 s and 1.154 s, respectively, including CLI startup.

Removing one completed export from the direct input list still returned 319 rows, but displaced 76 IDs from the complete queue. Manifest review rejected the missing export and a replacement export with the same row count. Both failures preserved the earlier queue byte for byte.

The PR checkout passed 23 review tests and the integrated checkout passed 71 focused tests. [Reproduction and raw evidence](https://github.com/apex-mochen/data-juicer/blob/2bd9d6bcaac185ffaee0a72c067b2515c66fd8f3/benchmarks/contamination_ngram/README.md#verify-the-complete-scored-batch-before-review)

## Prune batches against filled shortlists

Global and suite shortlists each expose a score/count cutoff once full. Later rows below that cutoff, or tied with its score and count, cannot beat the earlier candidates under the existing tie-break. The scanner applies this bound before ID decoding and heap candidate construction. It still validates provenance, record IDs, and suite scores for every input row.

I replayed four native scored Parquet shards and scaled them to 64 and 256 files by repeating the same ordered shards. Both arms used strict provenance, a 64-seat GSM8K reservation, distinct IDs, and the same projected 319-record queue.

| Scored shards | Scored rows | Baseline median | Pruned median |
| --- | ---: | ---: | ---: |
| 4 | 35,189 | 0.960 s | 0.959 s |
| 64 | 563,024 | 1.274 s | 1.148 s |
| 256 | 2,252,096 | 2.355 s | 1.849 s |

At 256 shards, **all five paired CLI runs improved and median throughput increased by 27.3%**. Candidate construction fell from 476,736 entries to 25,628. All 319 records, including scores and order, matched in every pair. The focused review suite passed 21 tests. A 128-case differential check also matched on physical-row and stable-ID selection, quota overlap, NaNs, and unsigned counts above the signed 64-bit boundary. [Reproduction and measurements](https://github.com/apex-mochen/data-juicer/blob/edbecb6fb4f091676296e623d0c2cc42750c7dba/benchmarks/contamination_ngram/README.md#prune-candidates-against-the-filled-review-shortlist)

## Project the scored shards before writing them

For standalone scoring recipes, `stats_export_columns: [id, text]` now writes those columns and the complete stats struct to `stats_export_path`. It preserves the retained training export, original scoring fingerprint, and provenance. A filter with a projected export stays at its own pipeline position when fusion is enabled.

I reran the native pipeline from 35,189 raw mixed-language inputs with a synthetic 16 KiB binary attachment per row. The run starts four scoring jobs with two workers each, uses the same warm reference cache, writes the scored and retained shards, and finishes with the same 319-record review. Each mode ran in each position across three rounds.

| Output mode | Scored shard size | Median review | Median total |
| --- | ---: | ---: | ---: |
| Full | 563.3 MiB | 1.294 s | 8.010 s |
| Projected review | 563.3 MiB | 1.045 s | 7.441 s |
| Projected scored shards and review | 13.2 MiB | 0.988 s | 7.822 s |

Early projection cuts **97.7% of intermediate bytes** in this workload. The total timings did not establish an incremental throughput gain over projecting only the review. Every mode produced identical per-suite scores in input order, byte-identical retained Parquet containing 8,701 records, and the same 319 ordered review records after selecting the requested fields. [Reproduction and individual trials](https://github.com/apex-mochen/data-juicer/blob/240cd09cffb78115d5e62ca2e05d18459a9982e3/benchmarks/contamination_ngram/README.md#project-scored-shards-before-the-review-job)

Locally the focused check passed 45 cases with GPU cleanup stubbed on the CPU-only machine. The broader selection also exposed `test_deduplicator_supported_exec_modes_are_exact`, which already fails on the earlier PR revision `719d7e9` because its expected registry omits `RayImageBTSMinhashDeduplicator`.

## Review only the payload columns an auditor needs

Repeat `--payload-column NAME` to keep fields such as `id` and `text` alongside the complete score struct. The CLI validates provenance and ranks all inputs with the same policies. It reads the requested payload from selected row groups when the Parquet field paths are unambiguous. The option also works with suite reservations, record-ID deduplication, and optional columns aligned across shards.

I replayed the full score-shard-to-review command with four native scored shards, 35,189 mixed-language records, a 64-seat GSM8K reservation, and a budget of 319. The wide fixture adds a synthetic 16 KiB attachment per row. Across five paired runs the wide fixture's median fell from **1.159 s to 0.962 s (+20.5% throughput)**, peak process-tree RSS fell from **554 to 171 MiB**, and the queue shrank from 5,314,172 to 84,319 bytes. The original-shard control took 0.962 s and 0.960 s. All 319 ordered IDs, texts, and complete scores matched in every pair. [Reproduction and per-run data](https://github.com/apex-mochen/data-juicer/blob/cecbf61b690017f7e1af23d9fd4484885fd4e688/benchmarks/contamination_ngram/README.md#project-payload-columns-in-the-review-queue)

## Quick reviewer verification

From the PR checkout, run the focused standalone suite with the repository's test runner:

```bash
PYTHONPATH=. python tests/run.py --tag standalone --mode regression \
  --test_dir tests/tools --pattern test_contamination_review.py
```

This runs 21 tests, including a subprocess smoke test that combines suite reservations, payload union, record-ID deduplication, and strict provenance. The smoke test verifies the full selected payload and preservation of the previous queue when a below-threshold row carries a different provenance digest. The projection tests also verify that the reader skips unselected fields and preserves literal dotted names.

[Postprocess usage and option examples](https://github.com/apex-mochen/data-juicer/blob/3947d1721b742a105abb35e6d2c6c0c42380cdbc/tools/postprocess/README.md#build-one-contamination-review-queue-from-independently-scored-shards)

## Integration with the current contamination PR heads

The updated combination includes this PR's cutoff change alongside #1226, #1277, #1279, and #1287. It passed 67 focused tests. The native replay kept cold and warm output identical on 35,189 raw rows, restored the same ordered 319-record queue after a rescoring retry, and rejected a mixed-provenance input without replacing the published queue. [Combined checkout](https://github.com/apex-mochen/data-juicer/commit/dd60647bb4368709fc0ec4f9b971312dd4528da5) · [Native replay and large-shard results](https://github.com/apex-mochen/data-juicer/blob/edbecb6fb4f091676296e623d0c2cc42750c7dba/benchmarks/contamination_ngram/review-cutoff-results.json)

## Shared review budget for independent scoring jobs

The existing `benchmark_contamination_filter` can export scored Parquet rows before filtering using `stats_export_path`. A training-data curation workflow that scores several shards in independent jobs needs one review queue over all their scores.

This CLI scans the stats column with a bounded heap and reads the requested fields from the row groups containing the selected candidates. It orders rejections by overlap ratio, matching n-gram count, then input shard and row order. The Parquet output preserves the exact scores and writes complete selected records by default. The input shards use a common scoring recipe and reference.

```bash
python tools/postprocess/contamination_review.py \
    --shards scored-000.parquet scored-001.parquet scored-002.parquet \
    --threshold 0.3 --budget 319 --output review.parquet
```

## Score provenance for independent scoring jobs

Schema-compatible shards can contain scores from different references or preprocessing settings. Set `record_score_provenance: true` to recompute scores from the current text and emit a digest over the effective n-gram index and score-affecting settings. The review CLI checks every recorded digest. Use `--require-score-provenance` to require it across the entire input. The review threshold is applied separately to exported scores.

Four independent Data-Juicer CLI jobs rebuilt the same 61,843-row reference and scored 35,189 mixed-language rows. Every row ID, overlap ratio, and matching n-gram count matched the prior run. With the 319-record budget, all selected rows and their order matched the prior queue after excluding the new digest field. The strict CLI rejected a different reference, changed lowercase normalization, and unsigned inputs. The existing queue checksum matched after each rejection.

The serial replay took 79.13 s including all four index builds, scoring jobs, and queue export, or 445 input rows/s. The merge took 0.910 s and reached 167 MiB sampled process-tree RSS. These timings describe the strict pipeline on a single complete replay. The performance comparisons below use separate workloads. All 23 focused tests passed through the standalone runner.

[Reproduction instructions and raw results](https://github.com/apex-mochen/data-juicer/tree/1342029e665ec097284fec88904d96cda1e7f122/benchmarks/contamination_ngram#validate-score-provenance-across-independent-jobs)

### Cost of strict provenance

Three paired replays at this PR revision used the same 35,189 rows, four independent reference index builds, two workers per job, and 319-row review budget. The unsigned median was 77.791 s (452.4 rows/s) and strict provenance took 78.516 s (448.2 rows/s). The paired differences were −0.114 s, +0.387 s, and +0.883 s. All score/count values, the ordered 8,396 retained IDs, and the ordered 319 review records matched after excluding the new provenance field.

The four scored files grew from 4,993,151 to 7,389,067 bytes. The Datasets 4.7.0 writer in those runs stored the nested digest as uncompressed plain text. In an isolated PyArrow rewrite of those same signed shards, changing only the digest leaf to dictionary encoding reduced the rewritten files from 7,387,829 to 4,995,361 bytes. Every scored row and the ordered strict queue matched, including the digest. The rewrite is a storage feasibility check. This PR's writer behavior is measured by the paired CLI runs above.

[Reproducible paired runs and encoding probe](https://github.com/apex-mochen/data-juicer/tree/546c56ff91884fbd52c3f9c2b5254f3189f6942c/benchmarks/contamination_ngram#measure-the-cost-of-strict-provenance)

### Native exporter compatibility

Replayed the same four previously scored shards through Data-Juicer's `Exporter.export_compute_stats` and the strict review CLI. The Datasets 4.8.4 writer used in the lockfile produced 7,392,209 bytes. Datasets 5.1.0 produced 4,628,216 bytes, a 37.4% reduction. The digest leaf used uncompressed plain encoding with 4.8.4 and Snappy plus dictionaries with 5.1.0. Every field in all 35,189 scored rows matched. Strict review selected the same complete 319 records in the same order with either writer and with both encodings mixed across shards.

The regression test mixes plain and dictionary-encoded Parquet. It also checks mismatched provenance on rows below the review threshold. All 10 review-tool cases pass through the standalone runner. This pipeline starts with existing scored rows. A later replay below recomputes scores and verifies the full pipeline in a standard virtual environment.

[Native export replay and raw results](https://github.com/apex-mochen/data-juicer/tree/b2dffb08cf127ee6f1e25bdb44a1d41c427380c1/benchmarks/contamination_ngram#check-the-native-exporter-with-two-datasets-writers)

### Typed scores and full CPU replay

Datasets 4.8.4 infers an empty stats dictionary as JSON and keeps that storage type during scoring. In a boundary test, round-tripping the overlap through JSON changed the value of a score equal to the 0.3 threshold. This update creates the contamination fields as an Arrow struct with an integer count, a float64 ratio, and a string digest when enabled. The standalone regression calls the normal filter and exporter and checks that a row at the threshold is retained.

I reran the entire pipeline from the ordered 35,189-row Parquet input on Datasets 4.8.4 and 5.1.0, with two CPU workers per job and independently rebuilt reference indexes for the four scoring jobs. A standard virtual environment resolved the earlier pickling failure caused by the local dependency overlay. For the replay I combined this branch with #1287 so standalone CPU cleanup could complete offline without PyTorch. All complete scored rows, 8,396 retained IDs, and 319 ordered review rows matched the prior results. The mixed-writer review matched as well.

| Datasets | Complete run | Scored Parquet |
| --- | ---: | ---: |
| 4.8.4 | 64.884 s | 7,389,067 bytes |
| 5.1.0 | 66.908 s | 4,625,074 bytes |

These are single complete runs at the recorded integration revision. Twenty-six focused tests passed on the same revision.

[Full CPU replay and raw results](https://github.com/apex-mochen/data-juicer/tree/d96e32c621b551f2075da10cb567e0ca2e881651/benchmarks/contamination_ngram#replay-full-cpu-scoring-and-review)

## Ranking-field projection on wide scored shards

The shortlist scan now asks the Parquet reader for the overlap ratio and matching n-gram count fields directly. Ambiguous dotted field names use the full stats struct. The output continues to include the complete records from the selected row groups.

This comparison uses the same 64-shard replay with 563,024 rows and a 319-row review budget. The wide case adds a synthetic 128-element float32 vector to each stats struct while preserving the original scores and row group boundaries. The auxiliary column occupies about 313 MiB of compressed Parquet column data in the replay.

| Scored workload | Read the stats struct | Read the ranking fields |
| --- | ---: | ---: |
| Narrow | 1.254 s / 203 MiB | 1.238 s / 207 MiB |
| Wide | 1.795 s / 281 MiB | 1.478 s / 261 MiB |

Each cell reports median CLI wall time and the largest sampled process-tree RSS across five runs. Both methods produced the same 319 complete records within each fixture. The narrow and wide fixtures selected the same IDs, scores, and counts in the same order. Eight standalone tests passed, including preservation of unprojected payloads in the output and custom dotted score keys.

[Projection benchmark and per-run results](https://github.com/apex-mochen/data-juicer/tree/8a0df7da11e628b62cffd24463f17531e1fd29ce/benchmarks/contamination_ngram#project-ranking-fields-from-wide-scored-shards)

## Scale validation on 64 scored shards

The Arrow shortlist change selects candidates in batches before transferring them to the Python heap. A batch contributes at most the global budget under the same score, match-count, and input-order comparison. The original 35,189-row fixture now sends 6,380 candidates to the Python heap, down from 26,793.

I replayed the four scored Parquet files 16 times to create a 563,024-row, 64-shard scale case with repeated rank ties. The global budget stayed at 319. Each cell shows the median of five complete CLI runs and the largest sampled process-tree RSS. Timings include input reads and writing the output Parquet queue.

| Merge method | Original 35,189 rows | Replay of 563,024 rows |
| --- | ---: | ---: |
| Materialize and sort all rows | 1.046 s / 211 MiB | 3.004 s / 907 MiB |
| Original projected selector | 0.975 s / 169 MiB | 1.301 s / 204 MiB |
| Projected selector with Arrow shortlist | 0.936 s / 169 MiB | 1.219 s / 197 MiB |

All methods produced the same 319 records in the same order with exact score and payload equality. Six standalone tests passed, including equal scores at a batch cutoff and matching counts above the exact integer range of binary64.

[Scale reproduction and per-run results](https://github.com/apex-mochen/data-juicer/tree/26231ac40f9509ae002dfa1df314568179cbfde2/benchmarks/contamination_ngram#scale-the-review-queue-to-64-scored-shards)

## Verification

Four independent CLI jobs scored 35,189 mixed-language rows against the same 61,843 references and retained the same 8,396 rows as the single-job run. The merged 319-row queue matched the single-job ranked trace from #1279 in order. Every field in each merged record matched a full-sort oracle.

| Merge implementation | Median CLI time | Input rows/s | Peak process-tree RSS |
| --- | ---: | ---: | ---: |
| Materialize and sort all scored rows | 1.053 s | 33,412 | 209 MiB |
| Project scores and load selected rows | 0.923 s | 38,120 | 169 MiB |

The merge table reports five paired runs, including CLI startup and Parquet output. The four scoring jobs together took 41.44 s. Scoring and projected merging took 42.36 s when run serially. A separate smoke test used the existing upstream scorer on two shards with 1,024 rows and matched the complete 31-row expected queue, so this tool can be used with the existing scorer. All five focused tests passed in the standalone suite.

[Benchmark script and raw results](https://github.com/apex-mochen/data-juicer/tree/ba4fa0aabeb4a9e86cba4cc916f952aeb8ec40c8/benchmarks/contamination_ngram#merge-a-review-queue-after-independent-scoring-jobs)

### Shared reference index in the full review flow

I tested the strict queue with the persistent index in #1279 and the CPU cleanup in #1287. With four scoring jobs and a 319-record global budget, reusing one index cut median end-to-end time from 53.315 s to 35.613 s across three paired replays. The timing includes the cache's first build and write. All 35,189 complete scored rows and all ordered retained and review records matched the prior replay.

The combined test also changes the reference bytes while preserving its path, size, and modification time. It verifies that the cache builds a new index and strict review rejects mixing the old and new provenance while preserving the prior queue.

[Paired results and reproduction](https://github.com/apex-mochen/data-juicer/tree/0a4de3b195d66197763489d329c35dc5e9b2c8cf/benchmarks/contamination_ngram#reuse-a-reference-index-across-signed-scoring-jobs)

### Strict review with four named suites

A fork validation branch combines this CLI with #1277 and #1279. Four independent CLI jobs produced the same signed 35,189 scored rows and 319 complete review records in all six runs. The queue matched a full-sort oracle and preserved each suite's score details. Replacing just one reference at the same path, length, and modification time built a new index for that suite and changed the common scoring digest. Strict review rejected mixing the old and new shards and preserved the existing queue byte for byte.

[Reproduction and raw results](https://github.com/apex-mochen/data-juicer/tree/0844977572388431f0d36bd45177a77239c7ae02/benchmarks/contamination_ngram#review-signed-multi-suite-scores-from-independent-jobs)

### Reserve review slots for named suites

Use `--reserve-suite NAME COUNT` to include high-overlap rejections from a named suite. A reservation ranks by that suite's ratio, matching n-gram count, and input order. Shared candidates use one queue slot. The global priority fills the remaining slots and sorts the assembled queue. The CLI scans the requested score leaves in one pass and bounds the total shortlist storage by the global budget plus the requested reservations.

Three paired replays used 35,189 queries, a shared 319-row budget, and three reference suites grouped by the original QQP, GSM8K, and Chinese PAWS-X sources. Each round scored four Parquet shards sequentially and ran both review policies against the same scored files. Reserving 64 GSM8K places increased above-threshold GSM8K matches in the queue from 26 to 64. Perfect-overlap selections moved from 319 to 282. Known injected copies reviewed increased from 65 to 66 out of 319. All queues matched a full-sort oracle, and the default global output matched the previous revision in all three rounds.

Median CLI review time was 0.909 s globally and 0.907 s with the reservation. Using the common measured scoring phase, median pipeline time through queue export was 63.744 s and 63.748 s, respectively. Eleven focused review tests passed on this branch and 47 scoring and review tests passed on the integration branch.

[Reproduction commands and raw results](https://github.com/apex-mochen/data-juicer/tree/4a4994495e3208be8315e8c635ec62a816b8dd20/benchmarks/contamination_ngram#allocate-review-slots-to-a-named-suite)

### Review independently scored shards with optional payload columns

Use `--union-payload-columns` when independently scored Parquet shards have different payload columns. The score struct must have the same Arrow type across inputs. The CLI preserves concrete types for shared payload names, accepts null placeholders, and fills absent fields with typed nulls when it loads the selected rows. Strict provenance validation still covers every scored row.

Four Data-Juicer jobs scored 35,189 queries and exported different combinations of five optional payload columns. The existing CLI required a pre-alignment rewrite. Direct union and rewrite-then-review selected identical complete 319-record queues across three paired trials, using the same suite reservation. Median score-through-review time was 20.201 s with rewriting and 20.125 s with direct union. In a 64-shard replay of the 563,024 scored rows, median scored-input-through-review time fell from 2.522 s to 1.387 s. Datasets 4.8.4 reloaded the direct queue with all five payload columns.

Tests cover reordered fields, literal dotted names, typed nulls, incompatible payload types, and mismatched provenance. The review suite passed 13 tests on this branch and 50 focused tests passed in the integrated scoring and review checkout.

[Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/tree/84d58283a6ae56ec2ec319c9209a407951ce6bc0/benchmarks/contamination_ngram#review-native-scored-shards-with-optional-payload-columns)

### Keep one review slot per stable record ID

Use `--unique-id-key id` on overlapping exports or a retried scoring shard. Each shortlist ranks distinct non-null string or integer IDs. The same ID selected by more than one suite uses one review slot, with global ranking filling the rest. Deduplication happens before per-batch truncation, and an ID-aware bounded heap carries candidates across shards.

Three paired replays used the same 319-slot budget and the 64-place GSM8K reservation. Adding one retried shard to the 35,189 native scored rows reduced distinct IDs in the physical-row queue to 251. Identity-aware ranking restored all 319 original records in the original order and recovered seven known injected copies (59 to 66). Median review CLI time was 0.906 s with physical-row ranking and 0.917 s with ID-aware ranking. With 64 intentionally overlapping shards and 563,024 rows, the same queue recovered from 20 to 319 distinct IDs in 1.305 s versus 1.361 s. On disjoint native inputs, the new option produced the same complete queue as the original review.

Sixteen focused review tests passed on this branch. The integration checkout passed 53 scoring and review tests including duplicate rows before a batch cutoff, later higher-ranking copies, missing IDs, and overlapping suite reservations.

[Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/tree/62c053aa5ead5bd7e6f4fb8e7947882ca9e4854d/benchmarks/contamination_ngram#spend-one-review-slot-per-stable-record-id)

## Shared shard receipts in cohort integration

The [cohort integration](https://github.com/apex-mochen/data-juicer/commit/760dd51a8d05c03c44928ff3ef13aea99daaa110) verifies each distinct scored shard once per invocation. It compares every declaration to the verified receipt and checks file versions before publishing any certificate.

Three paired strict CLI runs over four overlapping cohorts reduced median time from 5.687 s to 5.257 s when the cohorts shared a 1,137,308-row pool. The bytes hashed fell from 557.79 to 143.13 MiB. All ordered 319-row queues and certificates matched. A conflicting receipt for a shared path caused the CLI to reject the whole batch. [Reproduction and raw measurements](https://github.com/apex-mochen/data-juicer/blob/1e7139bfaa8022a4b98e661792805f26be8e0481/benchmarks/contamination_ngram/README.md#verify-shared-scored-shards-once-across-cohorts)

### Exact shortlist reuse across cohorts

The [integration follow-up](https://github.com/apex-mochen/data-juicer/commit/b5e8548bcabff2269193b41a6214a16f3d29f7f9) ranks each shared shard once, merges its exact shortlist in each cohort's manifest order and releases it after its final use. Per-cohort provenance checks, distinct-ID ordering and the tail certificate still apply.

Both comparison arms reuse verified receipts. In three alternating pairs on four cohorts sharing 1,137,308 scored rows, median strict CLI wall time fell from 5.268 s to 4.201 s. Maximum sampled process-tree RSS moved from 476 MiB to 516 MiB. All 24 paired 319-row queues across both workload sizes matched their controls in row order, scores, reference evidence and certificate metadata. The native test runner passed 35 review regressions. [Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/blob/ec14fbc7962c93a948d95023191b0741e4c1d4da/benchmarks/contamination_ngram/README.md#reuse-exact-shortlists-for-shared-score-shards)

### Shared payload materialization

The [integration patch](https://github.com/apex-mochen/data-juicer/commit/ac07fef484426d2d7437e1e4a23ffe5d85c19640) reads the union of selected positions from each compatible shared shard once and stages the projected rows as Arrow IPC. Each cohort reconstructs its own shortlist in rank order and the batch checks the source versions before publication.

With shortlist and receipt reuse enabled in both arms, three alternating pairs on the expanded workload reduced median strict CLI time from 4.129 s to 3.247 s and maximum sampled process-tree RSS from 516 to 339 MiB. All 24 paired 319-row outputs across both workload sizes matched in scores, order and certificate metadata. The native test runner passed 36 regressions, including rejection when a shard changes after staging. [Reproduction and raw timings](https://github.com/apex-mochen/data-juicer/blob/3584eda9158be04531a7563592fbf8b2d39e81ea/benchmarks/contamination_ngram/README.md#read-the-union-of-selected-payload-positions-once)

### Exact reference evidence across runs

The [integration follow-up](https://github.com/apex-mochen/data-juicer/commit/8ad129ab51772f91fd8f6835d56826edd0f6a8ba) adds `--reference-evidence-cache` for an optional SQLite cache. It binds cached integer match records to the reference bytes, matching settings and candidate fingerprints. A run with missing candidates uses the exact scanner for those candidates, and every queue still validates its scores and reference certificate.

Across three repetitions with fresh CLI processes, the native rolling workload took 4.343 s without a cache, 4.359 s with an empty cache and 1.369 s with a populated cache. The expanded workload took 3.370 s, 3.293 s and 1.741 s. All 48 cached 319-row outputs matched their controls in score, order and certificate metadata. Changing the reference bytes caused strict provenance validation to reject the batch on an existing cache. The native runner passed 37 review tests. [Reproduction and raw measurements](https://github.com/apex-mochen/data-juicer/blob/a29dcda40517ec3ece6a9777933fb03c9c590d09/benchmarks/contamination_ngram/README.md#reuse-exact-reference-evidence-across-independent-runs)

</details>
