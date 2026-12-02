# Concurrent MinHash on mixed-length documents

The control is Data-Juicer main `00191e7` and the candidate is [#1330](https://github.com/datajuicer/data-juicer/pull/1330) at `91d6985`. Both use the same rebuilt native extensions. This replay uses eight local Windows Ray CPU slots, with four native hash actors observed in every run.

Each run reads 1,024 rows across eight Parquet files. The fixture consists of two copies of 384 original FineWeb documents and 128 disjoint 65,536-character windows of the pinned FineWeb corpus. The independent band-key check found one collision between different texts at row IDs 76 and 394. They are ordered in the same input file to make the expected representative independent of worker scheduling. All six runs retained the same 511 complete records in the same order. All four actor calls overlapped at least once in every run.

| Measure, three alternating pairs | Main | Candidate |
| --- | ---: | ---: |
| Median maximum actor lifetime working set (MiB) | 422.1 | 232.9 |
| Median sampled process-tree summed RSS peak (MiB) | 3,704.5 | 3,611.2 |
| Median full-session input rows/s | 92.08 | 89.49 |

Actor peaks fell 44.8%. The process-tree figure fell 2.5% and median full-session throughput fell 2.8%. The process-tree sampler runs throughout cluster startup, the Data-Juicer recipe, and shutdown. Its 25 ms interval can miss brief peaks, and summing RSS includes each process's view of shared memory. Actor high-water measurements and process-tree totals describe different scopes. [Raw pairs and actor event traces](results.json)

Use the same two checkouts and FineWeb file as the [single-actor replay](../README.md). Run each arm from its own checkout with a fresh output directory. Record driver stdout and stderr under the same basename as the output directory, for example:

```powershell
python E:/replay/concurrent/replay.py E:/replay/fineweb.parquet E:/replay/output/mixed-1-before *> E:/replay/output/mixed-1-before.log
python E:/replay/concurrent/signature_oracle.py E:/replay/output/mixed-1-before/inputs
```

Use `mixed-{pair}-{arm}` for pairs 1–3 and arms `before` and `after`. Alternate order as before/after, after/before, and before/after. Keep Ray's session logs under `RAY_TMPDIR` until collecting the results:

```powershell
python E:/replay/concurrent/collect.py E:/replay/output E:/replay/output/results.json
```

Codex executed the comparison using Python 3.12.14, Ray 2.52.0 and PyArrow 26.0.1.
