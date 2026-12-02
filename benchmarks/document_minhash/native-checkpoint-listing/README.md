# Keep native MinHash on the committed checkpoint listing

This replay covers the transition from validated native hashing to full-row filtering in [Data-Juicer #1325](https://github.com/datajuicer/data-juicer/pull/1325). Each case constructs two Parquet inputs with 4,096 rows and 1,024 distinct documents. The fixture changes the isolated checkpoint after hashing succeeds and the bands merge, before the filter can read the rows.

| Checkpoint event | Previous head `d248645` | Candidate `2350573` |
| --- | --- | --- |
| Healthy run | Published 1,024 | Published 1,024, same full records |
| Move one hashed shard outside the checkpoint | Published 512 | Read failed, no output published |
| Add a valid Parquet shard carrying a novel UID | Published 1,025 | Published the original 1,024 |
| Fresh recovery run | Published 1,024 | Published 1,024, same full records |

The candidate has one checkpoint discovery feeding the projected hash plan and the full-row filter plan. In each candidate run, the physical Parquet datasource received a projection of only `text` and `__dj__uid` for hashing. The reports include the planned file counts and column selections, plus SHA-256 over all retained fixture fields ordered by ID, when publication succeeds. Ten focused native test cases passed on the same runtime. These timings exercise correctness under controlled faults and serve as per-run diagnostics.

Reproduce using each exact checkout in turn with the compiled native extensions installed. The replay uses Python 3.12.14, four CPU slots on Ray 2.52.0, and PyArrow 26.0.1. Use a fresh output path. Codex ran both variants locally.

```sh
python replay.py ./before-work before
python replay.py ./after-work after
```

[Baseline results](before.json) · [Candidate results and physical read plans](after.json)

## Minimum supported Ray and current main

Data-Juicer declares Ray 2.51.0 as its minimum. The two checkpoint variants above were replayed with the official CPython 3.12 Windows wheel at that version. All four cases showed the same publication outcomes as on 2.52.0. The candidate's Parquet plan still projected only text and UID for each hash run. [Wheel verification](ray-251-wheel.json) · [Previous head on 2.51.0](ray-251-before.json) · [Candidate on 2.51.0](ray-251-after.json)

Ray 2.51.0 also treated a renamed checkpoint shard with the suffix `.moved` as an input if it still contained valid Parquet bytes. This allowed hashing to see the original row count even after a supposed shard quarantine. Both MinHash paths now select the `.parquet` extension explicitly. On 2.51.0, the old Python and native paths continued after the rename, and both updated paths rejected the incomplete checkpoint with the expected row-count error. [Python change](https://github.com/apex-mochen/data-juicer/commit/3e338175d243bdb77460b45eda807893ca59c0c8) · [Native change](https://github.com/apex-mochen/data-juicer/commit/275e0d9188f270f324ff619d8215d60881634c58)

The combined validation branch integrates upstream main `00191e7`, the listing fix and both extension filters. Thirty-three targeted Python/native replay and empty-Parquet tests passed on each Ray version. A standard `tools/process_data.py` Ray recipe ran on 2.51.0 and 2.52.0 with four CPU slots and PyArrow 26.0.1. Each run read four Parquet input shards carrying the same 1,536 distinct FineWeb documents and nested metadata, for 6,144 records altogether. Both runs published exactly 1,536 rows in 30 Parquet files. All original fields matched their input, and both sorted and read-order content digests matched across releases. The payload value in each nested metadata record is deterministic fixture data. One healthy run per version checks compatibility and provides diagnostic timings. [Ray 2.51.0 receipt](fineweb-ray-251.json) · [Ray 2.52.0 receipt](fineweb-ray-252.json)

Generate the pinned FineWeb input with the [FineWeb sample builder](https://github.com/apex-mochen/stem-data-lab/blob/46e8b3aedc1db053100d7b0bccb94540681485ad/experiments/ray-data-expression-bundling/prepare_fineweb.py). From the integrated Data-Juicer repository root, run the recipe harness once per Ray version with a fresh output path and native extensions built from that checkout.

The two Chinese and English deduplication fixtures also passed on Ray 2.51.0 with the distributed test tag. The local sparse checkout lacks the media fixtures and optional Lance dependency used by the broader exporter suite. The validation here covers the specified Ray MinHash and Parquet paths.

```sh
python benchmarks/document_minhash/native-checkpoint-listing/fineweb_recipe.py ./fineweb.parquet ./ray-version-work
```
