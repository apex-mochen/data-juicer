# Review of sparse cached statistics for `code_structure_filter`

This replay exercises [Data-Juicer PR #1335](https://github.com/datajuicer/data-juicer/pull/1335) at `a9526ef73792504c6db234289244562087269a07` for [issue #1203](https://github.com/datajuicer/data-juicer/issues/1203). The input contains 61 real Python sources from that repository and one malformed control. One input starts fresh. The other has `code_parse_ok: true` cached on the first row and leaves statistics absent from all remaining rows.

| Revision | Fresh output | Partial cache output | CLI exit |
| --- | ---: | ---: | ---: |
| PR head | 61 | 1 | 0 in both runs |
| PR head with the optional patch | 61 | 61 | 0 in both runs |

On the unmodified head, rows with null statistics raise a `TypeError` during computation. The row with only a parse flag later raises a `KeyError` for `code_comment_ratio`. The completed command writes an output even with skipped rows. The patch initializes null statistics and recomputes the four related scores whenever the cache is incomplete. Other entries in the statistics dictionary are preserved.

All 61 recovered rows matched the clean export's IDs, text, row order and parse flags. The largest absolute numeric difference was below `5e-11`. The clean path writes a JSON extension value with rounded floats, while the partial-cache path retains a typed Arrow struct. On clean input, the optional patch's full decoded output exactly matches the unmodified head. The existing filter suite passed all 10 tests after applying the patch.

Run the script with a checkout of the pinned PR head. Apply `optional-fix.patch` with `git apply --unidiff-zero` in a separate checkout of that head for the second run. The script reads tracked contents from Git when preparing fixtures, so the filter's own source text is identical in both inputs.

```sh
python replay.py ./pr-head ./baseline-run
python replay.py ./patched-head ./candidate-run --fixtures ./baseline-run/fresh/input.jsonl
```

## Author revision and typed cache

The author revision `653c89337d08135cfff23d224aba22b5fe4a0ee0` exports all
61 valid source files in the original JSONL replay. The original malformed
control is filtered. A second input stores the same rows in Parquet with a
typed stats struct. It includes one complete cache row, one row with two
missing numeric fields, one row with a null parse flag, and absent caches on
the other rows.

| Revision | JSONL partial cache | Typed Parquet partial cache |
| --- | ---: | ---: |
| `a9526ef` | 1 | — |
| `653c893` | 61 | 60 |
| `653c893` with [typed-cache.patch](typed-cache.patch) | — | 61 |

The typed struct exposes keys for null fields. At `653c893` this bypasses
recomputation. The filter logs a comparison with `None` and exports 60 rows
with exit code 0. The suggested patch treats null fields as missing and
preserves complete cached values, including zero. The recovered rows match
the original clean export in IDs, text, order, and parse flags. The maximum
absolute score difference is `4.848484808084308e-11`. All 15 filter tests
passed with the patch. The new regression errors at `653c893`.

The runs use the standalone CLI on Windows with Python 3.12.14,
datasets 4.8.4, and PyArrow 26.0.1. To replay from the original and author
checkouts, use a fresh working directory for `proof` and leave each checkout's
committed fixture files unchanged.

```sh
mkdir proof
python replay.py ./original-head ./proof/original
python replay.py ./author-head ./proof/author --fixtures ./proof/original/fresh/input.jsonl
python typed_cache.py ./author-head ./proof author-typed
git -C ./author-head apply --unidiff-zero /absolute/path/to/typed-cache.patch
python typed_cache.py ./author-head ./proof candidate-typed
```
