# Document MinHash benchmarks for Data-Juicer #1283

The benchmark runs the default Data-Juicer executor in fresh subprocesses with identical Parquet inputs and compares the exported dataset and duplicate traces byte for byte. It includes process startup, dataset loading, character MinHash, clustering, tracing and JSONL export. Peak RSS is the sampled sum for the process tree. The phase times are derived from executor log messages.

## Prepare inputs

Use the pinned QQP validation Parquet, GSM8K training JSONL and Chinese PAWS-X training Parquet. The script joins each pair with a newline, assigns an ID from the source row ordinal and shuffles the mixed corpus with seed 29. It benchmarks the first quarter of each source and the full mixture. No synthetic repeats are inserted. [QQP validation](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet) · [GSM8K training](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [PAWS-X Chinese training](https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/4cd8187c404bda33cb1f62b49b001115862acf37/zh/train-00000-of-00001.parquet?download=true)

Use one Data-Juicer Python environment for both checkouts with PyArrow and psutil available. The recorded runs used Python 3.12.14 and Datasets 4.7.0 on Windows. Use baseline `0bb106602bd621e4f84f280580a5a494ca407bc6` and the candidate revision in `results-quarter.json`.

```bash
python benchmarks/document_minhash/benchmark_multilingual.py \
  --before ../baseline --after ../candidate --output ./minhash-quarter-run \
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet \
  --workers 4 --pairs 2 --workloads quarter
```

Run the same command with `--output ./minhash-full-run --workers 2 --workloads full` for the full corpus and its recorded worker configuration.

The cache comparison runs two jobs per version against the same quarter-scale input. The work directories differ across jobs and each version uses its own Hugging Face cache. Use the original PR head `835652beb44a6000c096636a201e5c71f4446b01` for `--before` and the candidate revision in `results-cache.json` for `--after`.

```bash
python benchmarks/document_minhash/benchmark_warm_cache.py \
  --before ../original-pr --after ../candidate \
  --input ./minhash-quarter-run/quarter/input.parquet --output ./minhash-cache-run --workers 2
```

Both runners write detailed `benchmark.json` reports. Keep the run directories local because the generated Parquet and trace files contain source text.
