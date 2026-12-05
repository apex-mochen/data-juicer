# Data-Juicer word-list filtering performance

Baseline `66797faf55b76a1e1ac7531a303fbd65883c98c2`. Candidate `d8ea4dd`.
Windows 11, Core i9-14900HX, Python 3.12.14, datasets 4.8.4, one Data-Juicer worker.
Three fresh processes per variant and workload, alternating execution order.

## Results

| Input | Full CLI median seconds, main → candidate | Full CLI peak MiB, main → candidate | Scoring peak MiB, main → candidate |
| --- | ---: | ---: | ---: |
| 8,192 natural CC-News rows | 20.349 → 19.432 | 254.65 → 254.92 | — |
| 24 rows with a 1,048,576-character document | 16.199 → 14.887 | 212.39 → 211.82 | 214.16 → 191.87 |
| 24 rows with a 4,194,304-character document | 13.614 → 13.060 | 239.23 → 239.46 | 301.74 → 210.86 |
| 24 rows with a 12,582,912-character document | 15.140 → 13.639 | 312.77 → 312.73 | 536.12 → 265.13 |

The largest document's two-stage scoring time fell from 2.820 to 1.614 seconds. The Windows peak working set in the isolated scoring process rose about 2.6 MiB above its median starting RSS on the candidate. The full CLI peak was effectively unchanged.

All 24 CLI invocations matched the ordered Parquet readback by field, including scores and retained IDs. The natural batch retained 8,183 rows and each long-document batch retained all 24. Both score values matched exactly in every isolated scoring run. The long documents repeat the text of the first 24 natural rows until the prescribed character length. These are stress inputs. The ordinary corpus timing is descriptive, and the measurements cover one machine.

## Reproduction

Use Python with Data-Juicer's dependencies, PyArrow, Hugging Face Hub and psutil. The operator peak measurement uses the Windows working set high-water mark. On other platforms the CLI script falls back to sampled RSS.

```bash
python prepare_inputs.py fixtures
python compare.py --main /path/to/main --optimized /path/to/candidate --source fixtures/cc-news.parquet --assets fixtures/assets --output replay
python measure_operators.py --main /path/to/main --optimized /path/to/candidate --input replay --assets fixtures/assets --output scoring.json
```

`prepare_inputs.py` selects the first 8,192 eligible articles from the first Parquet shard of the [pinned CC-News release](https://huggingface.co/datasets/vblagoje/cc_news/tree/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text). Eligibility requires at least 64 case-folded word matches. The script verifies the project word-list assets against their recorded SHA-256.

See [full CLI measurements](cli-results.json) and [isolated scoring measurements](operator-results.json) for all repetitions.
