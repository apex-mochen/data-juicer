# Concurrent Data-Juicer model cache fills

This comparison runs four independent `dj-process` jobs at a time. Each job reads the same first 8,192 records of the pinned [CC-News Parquet shard](https://huggingface.co/datasets/vblagoje/cc_news/blob/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet), runs the real `language_id_score_filter` with `lang=en` and `min_score=0.8`, and exports JSONL with language scores. A barrier releases all four jobs at their first model lookup. Each group gets a fresh shared model cache and per-job isolated dataset caches. The first group on each revision is also replayed with its model cache populated.

The script serves the [FastText `lid.176.bin` weights](https://fasttext.cc/docs/en/language-identification.html) from a loopback HTTP server on the same machine. The file used here is 131,266,198 bytes with SHA-256 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`. Only the model base URL and the first-lookup synchronization are overridden. The script records requests, completed response bytes, cached copies, exit codes, output digests, and elapsed time from job launch through all job exits.

Install Data-Juicer's dependencies and `fasttext-predict==0.9.2.4` into the Python environment, and use separate source checkouts of main `66797faf55b76a1e1ac7531a303fbd65883c98c2` and the candidate `629ee42`. The reference measurements used Windows, Python 3.12.14, datasets 4.8.4, and a shared local filesystem for the model cache.

```console
python replay.py --main /path/to/main --patch /path/to/candidate --model /path/to/lid.176.bin --input /path/to/train-00000-of-00005.parquet --out /path/to/new-output-dir --pairs 3
```

Compare `results.json` and the individual console logs under the output directory. A group with failed jobs contributes to completion and download counts. Use wall time only alongside completion rates, since a process that fails early does less work. The loopback test measures the number of duplicate transfers and same-host concurrency behavior. Network-mounted caches and remote model-service latency require separate measurements.

| Measurement | Main | Candidate |
| --- | ---: | ---: |
| Completed jobs across three cold groups | 9/12 | 12/12 |
| Model GETs per cold group | 4 | 1 |
| Model bytes per cold group | 525,064,792 | 131,266,198 |
| Complete model copies left per cold group | 2 | 1 |
| Cold group wall time, median | 17.34 s | 16.77 s |
| Warm group wall time, one group | 15.74 s | 15.29 s |
| Model GETs in the warm group | 0 | 0 |

Every completed job exported 7,975 records with the same JSONL SHA-256 (`8dbcbcabb437d4f00338342b8a616c4aeeb8678702719b3a189697550228d16f`). The digest covers row order and serialized language scores. Each baseline cold group included a failed worker whose download collided with an already-existing cache filename. See [the captured results](results.json) for individual runs.
