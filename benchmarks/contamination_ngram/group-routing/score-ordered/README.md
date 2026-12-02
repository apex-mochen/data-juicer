# Score-ordered stress test for review group reservations

When later shards have steadily higher scores, an existing group's heap cutoff can admit every eligible row in the next batch. An initial single-pass prototype forwarded all those rows individually. The bounded version retains each group's batch shortlist before emitting Python candidates.

Each of four synthetic inputs contains 16,384 eligible records, 997 stable IDs and 15,387 repeat occurrences. Repeated IDs appear within and across the two shards. Scores rise strictly in physical order, from just above 0.5 to 0.75. Each CLI invocation processes eight 2,048-row batches, reserves one slot per named group, and writes 319 unique records including their selection reasons. An independent descending scan computes every expected output field, group seat, representative and source coordinate.

| Group layout | Emitted group candidates per batch, baseline / initial prototype / bounded | Peak process working set (MiB), same order |
|---|---:|---:|
| One reserved, one active | 1 / 2,048 / 1 | 139.0 / 138.9 / 138.6 |
| 32 reserved, one active | 1 / 2,048 / 1 | 138.5 / 139.1 / 139.0 |
| 32 active, 98.4% of rows in one group | 32 / 2,048 / 32 | 139.0 / 139.0 / 138.9 |
| 32 active, uniform round-robin | 32 / 2,048 / 32 | 139.0 / 139.3 / 138.9 |

The candidate counts in the table hold for every batch, including the first. A wrapper on the score scan counts the group candidate objects passed to the shared shortlists. All 12 CLI runs matched their independent full ranking, and all three implementations wrote byte-identical Parquet files for each layout. Peak working set was sampled from the process-lifetime OS high-water mark after verification, in a fresh process per cell. These single samples include imports and oracle reads. They do not establish a memory improvement. This stress test measures candidate amplification and output correctness on deliberately score-ordered inputs.

The final source file has Git blob ID `7d84b296cd41aeb5f5461765aa3bb31fd1d611ec`. No individual group emitted more than its one seat in any batch. The prototype emitted up to 2,016 candidates from a single group in the skewed layout and 64 in the uniform layout.

## Reproduce

Use the environment for the main Data-Juicer queue benchmark, with Data-Juicer dependencies including PyArrow, NumPy and psutil installed. Supply a clean checkout at `d78b89f427bbb5488658e3bffbfd8d2343f5d592` as `BASE` and the bounded candidate checkout as `FINAL`. The diagnostic prototype is optional. To include it, apply the provided patch in a separate worktree at the baseline revision.

```sh
git -C "$BASE" worktree add --detach "$PROTO" d78b89f427bbb5488658e3bffbfd8d2343f5d592
git -C "$PROTO" apply /absolute/path/to/ungated-prototype.patch
python adverse_routing.py ./fixtures --baseline "$BASE" --candidate "$FINAL" --prototype "$PROTO/tools/postprocess/contamination_review.py"
```

The command recreates the fixtures, writes `fixtures/results.json`, and exits with an error on any mismatch. The result records input and output digests, source fingerprints, batch counts and per-process working set. Source file byte digests can vary with checkout line endings.
