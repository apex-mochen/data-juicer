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
