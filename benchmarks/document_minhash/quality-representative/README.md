# Selecting a MinHash cluster representative by quality score

This prototype adds an opt-in `representative_score_key` to the standalone document MinHash operators on Data-Juicer main `00191e7`. It runs the usual MinHash and union-find steps first. Selection then reads just the score column and keeps one row per connected component. The highest finite score wins. Null and nonfinite scores rank below all finite scores. Ties preserve the original priority, which is input position for the standard operator and the smallest UID for its UID variant. Exports retain input row order, and duplicate traces start with the actual retained sample.

### Natural FineWeb-Edu control

The ordinary recipe and score-aware recipe each retained 16,383 of 16,384 rows across four sample shards. The input contained one component with two records. The retained score switched from 2.546875 to 2.671875. The two texts came from different crawls and had a five-word shingle Jaccard similarity of 0.545. This is an LSH collision, so the record illustrates a representative change without establishing duplicate precision. Both outputs covered 12,912 hosts.

### Controlled near duplicates

The first 2,048 rows of the pinned sample are the sources. The other 2,048 rows in the same shard are held out. The fixture inserts 857 variants immediately before their source documents, appends a fixed navigation footer to each variant, and subtracts 1 from a separate selection score. The original FineWeb-Edu score column remains intact. The variants have a median five-word shingle Jaccard similarity of 0.977 to their source documents, with a minimum of 0.933.

The nine full Data-Juicer runs covered three policies. Each retained one row for each of the 2,048 sources and covered the same 1,730 hosts. For every policy, its three Parquet exports matched byte for byte. [Per-run output hashes and timing](controlled-results.json)

| Policy | Injected variants retained | Order | Median input rows/s |
| --- | ---: | --- | ---: |
| Earliest row | 857 | Input | 208.08 |
| Score-aware MinHash | 0 | Input | 210.59 |
| Presort by score, then MinHash | 0 | Descending score | 209.76 |

The presort recipe was suggested in [upstream review](https://github.com/datajuicer/data-juicer/pull/1266#issuecomment-7337978087). It uses `topk_specified_field_selector` with `top_ratio: 1.0` before standalone MinHash. Presort and score-aware MinHash selected exactly the same records under the finite numeric scores in this experiment. Presort orders the whole export by score, while the prototype preserves the order of retained rows. The timings are close at this scale.

The score offset provides a known ranking for a regression fixture. It does not estimate how well a quality classifier detects boilerplate.

### Equal-budget language modeling

The model is a 67,456-parameter, two-layer causal Transformer. Both policies use the same architecture, optimizer, random seeds, and number of UTF-8 byte tokens. Each pair evaluates the same windows from held-out original documents. The script verifies that none of the held-out document IDs are in either training set.

| Training byte tokens per seed | Baseline mean held-out nats/byte | Quality mean held-out nats/byte | Quality − baseline across three seeds |
| ---: | ---: | ---: | --- |
| 122,880 | 2.75812 | 2.76029 | +0.00117, +0.00879, −0.00345 |
| 491,520 | 2.59562 | 2.59791 | +0.00391, −0.00080, +0.00377 |

The small-model experiment showed no consistent held-out improvement from quality-aware selection.

The controlled study tests whether the operator enforces the chosen data policy, and the language model is a small measurement of its effect under one type of noise. It provides no estimate of foundation-model gains.

### Reproduce

The runs used Windows, Python 3.12.14, PyArrow 26.0.1, Datasets 4.7.0, NumPy 2.2.6, Hugging Face Hub 0.36.0, and PyTorch 2.8.0 on CPU. The upstream dataset revision is pinned in `prepare.py`. From an environment that can import this checkout and its dependencies, run the following with PowerShell.

```powershell
$checkout = (Get-Location).Path
$bench = Join-Path $checkout "benchmarks/document_minhash/quality-representative"
$work = "E:/minhash-quality-replay"
$env:PYTHONPATH = $checkout
python "$bench/prepare.py" "$work/fineweb-edu"
$shards = (Get-ChildItem "$work/fineweb-edu" -Filter "*.parquet" | Sort-Object Name).FullName
python "$bench/replay.py" $checkout @shards --output "$work/natural" --pairs 1
python "$bench/fixture.py" "$work/fineweb-edu/000.parquet" "$work/controlled-fixture"
python "$bench/replay.py" $checkout "$work/controlled-fixture/training.parquet" --output "$work/controlled" --score-key selection_score --include-presort
$baseline = "$work/controlled/1-baseline/output.parquet"
$quality = "$work/controlled/1-quality/output.parquet"
$holdout = "$work/controlled-fixture/holdout.parquet"
python "$bench/train.py" $baseline $quality $holdout "$work/model-122880.json"
python "$bench/train.py" $baseline $quality $holdout "$work/model-491520.json" --steps 640 --eval-blocks 768
python -m pytest -q tests/ops/deduplicator/test_document_minhash_deduplicator.py
```

The standalone MinHash test file passed all 14 cases, including four representative-policy cases. Codex implemented the prototype and executed the tests and measurements.
