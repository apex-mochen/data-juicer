# Does changing the mixture seed select different training rows?

The CLI uses source weights to allocate a row budget before concatenating the sources. The comparison uses 40,430 public QQP validation pairs and 7,473 GSM8K training examples, with one loading worker. Each invocation writes Parquet, which the verifier reopens to check every field, type, ID and position against an independent NumPy selection and Python shuffle.

| Across two 8,000-row exports with seeds 7 and 8 | Previous CLI | Updated CLI |
| --- | ---: | ---: |
| QQP / GSM8K rows per export | 6,000 / 2,000 | 6,000 / 2,000 |
| Rows in both exports | 8,000 | 1,407 |
| Rows unique to each export | 0 | 6,593 |

An omitted seed and explicit seed 42 each produced byte-identical Parquet across the two revisions. Repeating seed 7 preserved the file. Enabling the final shuffle preserved the selected IDs and matched the expected new order. The last trial requested 32,768 rows with the same 3:1 source weights. It took 24,576 QQP rows and 8,192 GSM8K rows, including one extra cycle of 719 GSM8K examples. Each revision matched its independent oversampling oracle. These trials check dataset composition and reproducibility.

## Reproduce

Download the [QQP validation Parquet](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet) and [GSM8K training JSONL](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl). The result files record both SHA-256 hashes and the Python package versions. With the standalone Data-Juicer CPU dependencies installed, run these commands from the root of the contributor fork in Bash.

```bash
git worktree add --detach ../mixture-before 16377cdbb939f89572c1e9d27e590acb625aadf8
git worktree add --detach ../mixture-after 278aac6a143f0662207d4c907dfd422d41b85704
bench=benchmarks/data_mixture/sample_seed
python "$bench/replay.py" --qqp validation-00000-of-00001.parquet --gsm train.jsonl \
  --checkout ../mixture-before --output ./replay-before
python "$bench/replay.py" --qqp validation-00000-of-00001.parquet --gsm train.jsonl \
  --checkout ../mixture-after --output ./replay-after --fixed
```

Each run consumes both full source files and performs seven independent CLI exports. The results include the row count, unique IDs, per-source allocation, ordered-ID digest and Parquet SHA-256 for each case. [Previous results](before.json) · [Updated results](after.json)
