# MinHash cache sampling on a corpus with an oversized record

Before deciding whether a worker should cache repeated signatures, the standalone operator probes up to 4,096 row positions with a 16 MiB string budget. Creating a PyArrow string scalar from a mapped column can copy its payload. The old probe did that before checking its size. In this revision the probe first examines a one-row Arrow slice. If its storage could exceed the remaining budget, it reads the UTF-8 byte length from the offsets. An oversized value ends the probe before scalar conversion. Index selection, nulls, multibyte strings and an exact fit at the budget boundary are covered by the regression test.

## Data and results

The public-text replay took 16,384 evenly spaced rows from a frozen 35,189-row QQP, GSM8K and Chinese PAWS-X fixture. The long-input variant replaced one text at the first sampled position with a 32 MiB ASCII token between two ordinary words. This placement deliberately exercises the budget check. The unmodified public texts provide the control. The second replay used repeated generated text to exercise an enabled worker cache. All measurements used Windows, Python 3.12.14, PyArrow 26.0.1, Datasets 4.8.4 and NumPy 2.5.5.

Each case ran three alternating baseline/candidate pairs. One fresh process opened a memory-mapped IPC file and recorded the increase in its OS peak working set during the probe. A separate fresh process ran the Data-Juicer CLI from Parquet input through MinHash, deduplication, retained and trace JSONL export and process exit with one worker. The two measurements have different scopes. The CLI helper sampled total process-tree RSS. Each arm had its own work directory and caching was disabled for the CLI output.

| Text fixture | Probe peak increase, MiB | Whole CLI peak RSS, MiB | Whole CLI time, s |
| --- | ---: | ---: | ---: |
| Public texts with one 32 MiB token | 64.56 → 0.70 | 832.88 → 780.70 | 6.605 → 6.499 |
| Original public texts | 4.27 → 4.37 | 689.80 → 689.46 | 6.267 → 6.319 |
| Generated repeats with one 32 MiB token | 64.59 → 0.71 | 810.73 → 777.38 | 6.141 → 6.089 |
| Original generated repeats | 0.69 → 0.78 | 685.51 → 686.92 | 5.52 → 5.55 |

All 24 CLI sessions matched their corresponding baseline retained and trace SHA-256. Both public-text layouts retained 11,221 rows and emitted 150 trace lines against a limit of 319. The ordinary generated-repeat probe enabled the cache in both versions. The other three layouts disabled it in both versions. The main benefit is avoiding the temporary allocation when the probe encounters an oversized record. The end-to-end times vary across these short runs. The results do not establish a general throughput improvement.

## Reproduce

Use the baseline and candidate Data-Juicer checkouts at commits `823c11b510907bf5fcc55619eaceaa3d5c8fcf60` and `0186041fad022c9ec4dc8637553094032e2ffb84`. Use a Windows Python environment with the dependencies above and psutil. The existing CLI benchmark helper used for both arms is pinned to [benchmark_multilingual.py](https://github.com/apex-mochen/data-juicer/blob/e5570d8fc988ef1426cbc2243ca678be8d7e54f1/benchmarks/document_minhash/benchmark_multilingual.py). Supply the directory containing that file with `--helpers`. Build the public input using the [35,189-query fixture instructions](https://github.com/apex-mochen/data-juicer/blob/365b471cafd4031d6863666c195f19e0984c631c/benchmarks/contamination_ngram/persistent-index-recovery/README.md#reproduction). The SHA-256 of `index-fixture/input.parquet` is recorded in the public results.

```sh
python benchmark_sample_budget.py --baseline before --candidate after --helpers helpers --public-input index-fixture/input.parquet --output public-replay
python benchmark_sample_budget.py --baseline before --candidate after --helpers helpers --output generated-replay
```

Run with an unused output directory. The probes and CLI run with the same Python interpreter. The parent compares every completed run against the first run in its layout. The raw files include individual times, RSS samples, probe decisions, line counts and SHA-256 values. [Public texts](public-results.json) · [Generated repeats](generated-results.json)
