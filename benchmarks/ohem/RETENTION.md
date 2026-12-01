# OHEM annotation at different retention ratios

The selector uses the final retained count after applying both `top_ratio` and `topk`. At 50% retention or less, it selects rows and annotates their losses from the top-K heap. Above 50%, it records the losses in input order during scoring, annotates in that order, and then selects and reorders the result.

## Reproduction

From the root of the benchmark branch, save the upstream and previous PR versions of the selector, then run the harness. The harness compares their `process()` methods in the same runtime and uses Data-Juicer's JSONL exporter for every arm.

```sh
git show a2c99fdcac4d472ae95e6f5f5ec99ae4c733dc5d:data_juicer/ops/selector/image_ohem_selector.py > /tmp/ohem-upstream.py
git show e2c1f2b1fb1d9f1e628289fe9bb20748c4337846:data_juicer/ops/selector/image_ohem_selector.py > /tmp/ohem-previous.py
PYTHONPATH=. python benchmarks/ohem/benchmark_ohem_retention.py \
  --upstream /tmp/ohem-upstream.py --previous /tmp/ohem-previous.py \
  --output /tmp/ohem-results.json
```

The fixture uses 20,000 synthetic rows with either 128 B or 4 KiB of ASCII text, an existing quality statistic, empty image lists, and deterministic CPU scores. The highest scores appear last, making output order the reverse of input order. The batch size is 256. Arrow caching was disabled. Each arm ran a warmup and three measurements, with arm order rotated. Timings cover scoring, selection and JSONL export. The harness checks that every input was scored once, checks the exported IDs and losses, and compares SHA-256 across all three implementations.

## Results

| Text per row | Retention | Selector upstream / previous / revised | Selector + export upstream / previous / revised |
| --- | ---: | ---: | ---: |
| 128 B | 50% | 0.589 / 0.475 / 0.475 s | 0.715 / 0.519 / 0.516 s |
| 128 B | 51% | 0.625 / 0.487 / 0.589 s | 0.722 / 0.532 / 0.708 s |
| 128 B | 99% | 0.623 / 0.866 / 0.589 s | 0.807 / 0.950 / 0.778 s |
| 128 B | 100% | 0.626 / 0.619 / 0.584 s | 0.813 / 0.823 / 0.776 s |
| 4 KiB | 50% | 0.648 / 0.518 / 0.501 s | 0.925 / 0.716 / 0.701 s |
| 4 KiB | 51% | 0.682 / 0.542 / 0.672 s | 0.942 / 0.740 / 0.938 s |
| 4 KiB | 99% | 0.671 / 0.925 / 0.643 s | 1.181 / 1.320 / 1.164 s |
| 4 KiB | 100% | 0.697 / 0.661 / 0.653 s | 1.211 / 1.206 / 1.161 s |

At 99%, the revised path recovered the regression against upstream. At 51%, the revised path was close to upstream, while the previous select-first path remained faster on both widths. The 50% cutoff is a conservative policy in this PR, and the crossover depends on the workload.

The 13 selector tests passed with a local Windows adapter for temporary-file reopening and the test framework's CUDA cache cleanup. The benchmark directly exercises CPU scoring, selector processing and the standard JSONL writer. It does not measure model inference, image decoding, or CLI startup.

[Per-run timings, checksums, and runtime versions](retention-results.json)
