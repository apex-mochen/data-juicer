# Regex-aware chunking on long documents

This replay compares Data-Juicer main `66797faf55b76a1e1ac7531a303fbd65883c98c2` with `fb6ca2a3ed33e3d3a8eab762827ab491cd4f21af`. The character-based `text_chunk_mapper` advances an offset through the source text. It copies only the current regex window and retains only the last match. The regex still sees an isolated window, which preserves anchors and lookarounds at its boundaries.

Each workload ran three pairs of fresh processes on Windows 11, Intel i9-14900HX, Python 3.12.14, datasets 4.8.4, PyArrow 26.0.1 and psutil 7.2.2. Run order alternated. The standalone CLI read Parquet, ran the mapper with one worker, and exported Parquet. The separate mapper measurement times chunk generation only, after loading the input and constructing the mapper. Peak working set includes process startup and input loading. CLI peaks are the maxima of the process high-water marks sampled every 15 ms while it was alive.

| Workload | Output chunks | CLI median, main → candidate | Mapper median, main → candidate | Mapper peak median, main → candidate |
| --- | ---: | ---: | ---: | ---: |
| 8,192 unchanged CC-News articles | 9,929 | 6.174 → 6.244 s | 17.2 → 16.8 ms | 311.69 → 312.03 MiB |
| 1 Mi-character document and 23 controls | 339 | 6.429 → 6.650 s | 78.7 → 2.0 ms | 195.16 → 192.87 MiB |
| 4 Mi-character document and 23 controls | 1,264 | 7.421 → 6.358 s | 1,275.5 → 7.3 ms | 225.85 → 217.11 MiB |
| 12 Mi-character document and 23 controls | 3,731 | 18.537 → 6.764 s | 11,457.9 → 23.0 ms | 311.92 → 285.12 MiB |

For the largest workload, the CLI's median peak working set was 201.49 → 201.26 MiB. The isolated mapper's peak fell by 8.6%. Whole-pipeline gains came from long documents under this configuration. Natural data and the 1 Mi-character workload did not show a full-pipeline speedup in this run.

All 24 CLI outputs matched their isolated mapper outputs and the other runs for that workload. The comparison hashes every output row's complete text and input row ID in order. The replay uses a 4,096-character maximum, 64-character overlap, and the default double-newline regex. The ordinary input is the first 8,192 eligible articles from the first [pinned CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/tree/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text). The long-document inputs repeat the first 24 articles and retain 23 unchanged articles as controls.

```sh
python replay.py --main ./baseline --candidate ./candidate --output ./replay
```

The command recreates input fixtures from the pinned shard, runs the configured CLI and writes all repetitions to `results.json`. Use `--prefix` to reuse an already prepared 8,192-row Parquet input. The test run included 12 local operator tests, covering window boundaries, overlap and a deterministic tokenizer double. Four model-backed cases and distributed execution were outside the replay.
