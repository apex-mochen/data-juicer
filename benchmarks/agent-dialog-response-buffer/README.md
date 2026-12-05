# Data-Juicer agent dialogue normalization replay

This replay measures whether accumulating response fragments before joining them reduces end-to-end time in `agent_dialog_normalize_mapper`. It compares the standard standalone CLI at `66797faf55b76a1e1ac7531a303fbd65883c98c2` and `06a0687e1e39c43dc9ea7dbecb821527b7d31635`. Each of the four workloads has three pairs of independent processes. Timing covers Python startup, input, normalization and Parquet export. It excludes fixture creation and output verification. Reported memory is the maximum sampled sum of the process and descendant working sets, sampled every 25 ms.

| Workload | Main → candidate median seconds | Main → candidate median rows/s | Main → candidate median sampled MiB |
| --- | ---: | ---: | ---: |
| 20 natural GSM8K tool rollouts | 6.252 → 6.244 | 3.199 → 3.203 | 519.83 → 519.52 |
| 8 constructed long turns, 6,144 fragments per turn | 6.486 → 6.420 | 1.233 → 1.246 | 526.81 → 525.22 |
| Same long turns with an 8,192-character cap | 6.564 → 6.613 | 1.219 → 1.210 | 525.17 → 524.32 |
| 8 constructed long turns with longer tool and assistant payloads | 7.175 → 6.541 | 1.115 → 1.223 | 547.04 → 543.78 |

All 12 pairs had the same full exported rows in the same order, including histories, flattened text, queries, responses, original messages and metadata. Each heavier uncapped trace combined 6,144 fragments from the real rollouts and repeated each fragment payload eight times. Those eight traces contain 5,051,940 input content characters in total. The resulting 9.7% median throughput gain is for this stress workload. The capped and natural results were close to baseline. The two added regression tests run under the standalone unittest runner, and `differential.py` verifies 2,500 seeded mixed conversations against main, including repeated truncation, Unicode, empty responses and tool markers.

Run on Windows using Python 3.12.14, `datasets` 4.8.4, PyArrow 26.0.1, psutil, Data-Juicer runtime dependencies and one Data-Juicer worker. Fetch `results/gsm8k-tool-rollouts/rollouts.jsonl` from the pinned [STEM Data Lab snapshot](https://github.com/apex-mochen/stem-data-lab/blob/e018ec86526a4c9989cb0074524b2be5c0d724e2/results/gsm8k-tool-rollouts/rollouts.jsonl). Its SHA-256 is `25a8423348a37120e52e3f933e0eedcb1a4946b1ba41bce539b42e1182685d1c`. Pass absolute paths and a fresh output directory. The timing script uses Windows working-set semantics. Distributed execution was outside this benchmark.

```console
python replay.py BASELINE_CHECKOUT CANDIDATE_CHECKOUT ROLLOUTS_JSONL FRESH_OUTPUT --cases long natural capped long-payload
python differential.py BASELINE_CHECKOUT CANDIDATE_CHECKOUT
```
