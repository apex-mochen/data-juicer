# Word repetition on long documents

The word repetition filter processes plain documents at or above 1 Mi characters
in 256 Ki character blocks, extending the boundary to the next delimiter when
necessary. It carries the last `rep_len - 1` words into the next block so each
cross-block n-gram is counted once.

Windows x64, Python 3.12.14, datasets 4.7.0, PyArrow 26.0.1, one standalone
worker. Baseline `66797faf55b76a1e1ac7531a303fbd65883c98c2`, candidate
`0c3038b473f56d77dcb85f8dd957a85837b9969f`. Three paired fresh processes per workload and mode.
End-to-end includes process startup, recipe parsing, Parquet read, filtering,
Parquet export, and exit. Peak is the Windows process peak working set. Scoring
time isolates `compute_stats_batched` and `process_batched` after loading inputs.

| Workload | Input rows | End-to-end seconds | Driver peak MiB | Scoring seconds | Scoring peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| natural | 8,192 | 11.28 → 11.01 | 247.73 → 247.47 | 2.36 → 2.21 | 295.39 → 294.92 |
| mixed-0.5m | 34 | 10.08 → 9.17 | 201.15 → 201.18 | 0.08 → 0.08 | 196.62 → 196.55 |
| mixed-2m | 34 | 11.89 → 11.81 | 201.29 → 201.06 | 0.45 → 0.40 | 242.36 → 221.95 |
| mixed-6m | 34 | 12.38 → 12.45 | 201.07 → 201.03 | 1.53 → 1.28 | 375.68 → 306.58 |
| mixed-12m | 34 | 13.26 → 10.05 | 201.12 → 200.62 | 2.59 → 1.80 | 554.55 → 411.28 |

Three additional pairs at 12 Mi characters sampled the driver and its live
descendants every 50 ms. Peak summed working set was **844.79 → 706.71 MiB**.
End-to-end time in these pairs was **13.77 → 12.93 s**.
The sum can count shared pages in more than one process. Raw results are in
[process-tree-results.json](process-tree-results.json).

The natural workload is 8,192 CC-News texts from the pinned Parquet shard in the
replay script. Each mixed workload adds a long document constructed from the
same corpus with varying repetition, the first 32 natural texts, and a short
single-word row. The scored fields, retained IDs and their order matched in
all pairs. The full exported records also matched. The natural workload uses
the short input path. Workload timings are local to this single-worker run.

```powershell
python replay.py --operator word --main $mainCheckout --candidate $candidateCheckout --output $newRun
python check_export.py $newRun
```

The replay fetches the fixed CC-News prefix unless `--prefix` supplies the same
8,192 records in Parquet. Results, input hashes and all-score digests are in
[results.json](results.json). Complete Parquet digests are in
[export-verification.json](export-verification.json).
