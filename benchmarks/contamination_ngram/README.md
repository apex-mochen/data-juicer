# Data-Juicer contamination index and n-gram benchmark

This benchmark compares the original persistent-index implementation in Data-Juicer #1279 with an implementation that builds n-gram hashes without materializing every n-gram string. It measures fresh standalone CLI sessions from process launch through JSONL export and exit, including reference index preparation or loading, worker startup and filtering. Peak RSS is the sampled sum for the process tree. Dataset transform caching is disabled on both revisions.

## Reproduce the input

Use the source files and deterministic full-mixture preparation in the [Document MinHash benchmark](../document_minhash/README.md). You can prepare just the input without running MinHash:

```python
from pathlib import Path
from runpy import run_path

minhash = run_path("benchmarks/document_minhash/benchmark_multilingual.py")
sources = minhash["read_corpora"](
    Path("qqp-validation.parquet"), Path("train.jsonl"), Path("paws-x-zh-train.parquet")
)
root = Path("mixed-corpus")
root.mkdir()
minhash["prepare"](root, sources, divisor=1)
```

The contamination harness shuffles the resulting 97,032 records with seed 431, sets aside 35,189 for scoring and indexes the remaining 61,843. It inserts 319 known positives by replacing the text of the first 319 sampled queries with reference text. This tests exact-copy detection. Similarity among the other source records is unlabelled, so the script reports decision parity and injected-copy detection.

## Run

Use the same Python environment for both Data-Juicer checkouts, with `datasets==4.7.0`, PyArrow and psutil. The revisions are recorded in `results.json`. Use a fresh output directory with space for multiple reference indexes and run outputs.

```bash
python benchmarks/contamination_ngram/benchmark_ngram_cli.py \
  --corpus mixed-corpus/input.parquet --before ../original-pr --after ../candidate \
  --output ./contamination-run --workers 2 --repeats 3
```

Cold sessions use an empty index directory. Warm sessions use the same cache entry built by the original revision. Both variants run the same `char` recipe with a 13-character n-gram and a drop threshold of 0.3. Execution order alternates across repetitions. The program checks the digest of every cache entry, the exported records and their stats, and the retained ID order. Finally, two audit sessions set the threshold to 1.0 and compare the scores and output for all queries, including the rows removed from the measured filtering sessions.

## Recorded results

Windows, Python 3.12.14, two data-processing workers. Each cell reports the median of three fresh sessions per revision. The peak RSS columns show the largest sampled process-tree RSS across those sessions.

| Reference index | Original seconds | Updated seconds | Original rows/s | Updated rows/s | Original peak RSS (MiB) | Updated peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 28.011 | 27.022 | 1,256 | 1,302 | 1,259 | 1,268 |
| Warm | 21.966 | 21.618 | 1,602 | 1,628 | 1,248 | 1,247 |

Cold operator preparation fell from 6.038 s to 5.290 s. Both revisions retained the same 8,396 records in the same order and rejected all 319 injected copies. They produced identical index bytes, retained exports and all-row audit stats. The [session results](results.json) include the individual timings and input and output digests.
