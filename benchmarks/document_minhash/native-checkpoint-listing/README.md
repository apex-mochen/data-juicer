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
