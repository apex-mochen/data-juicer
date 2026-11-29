# Data-Juicer recipe cache benchmark

This benchmark runs the normal CLI for four data-cleaning and deduplication operators. Each measurement starts two fresh jobs in distinct work directories with a common Hugging Face Arrow cache. The baseline and candidate have separate cache directories. The harness compares retained data and statistics JSONL byte for byte and reports new Arrow files and full CLI wall time.

Use the same Data-Juicer environment for both checkouts. The recorded runs use Python 3.12.14, Datasets 4.7.0 and two configured CPU workers on Windows. The exact baseline and candidate commits are recorded in `results.json`.

## Prepare the input

The input is the seeded quarter-size input from the [multilingual MinHash benchmark](../document_minhash/README.md). Download the three pinned files from that page and use the same names.

```python
from pathlib import Path
import sys

sys.path.insert(0, "benchmarks/document_minhash")
from benchmark_multilingual import prepare, read_corpora

output = Path("recipe-cache-input")
output.mkdir(exist_ok=False)
sources = read_corpora(Path("qqp-validation.parquet"), Path("train.jsonl"), Path("paws-x-zh-train.parquet"))
prepare(output, sources, divisor=4)
```

## Run the comparison

```sh
python benchmarks/recipe_cache/benchmark.py \
  --baseline ../main-checkout --candidate ../candidate-checkout \
  --input recipe-cache-input/input.parquet --output recipe-cache-comparison --pairs 2
```

The runner alternates the order of the two revisions and writes `benchmark.json`. Keep the run directories local because generated datasets and caches contain source text.
