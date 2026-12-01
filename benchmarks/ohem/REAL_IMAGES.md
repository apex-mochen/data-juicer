# OHEM retention through the image CLI

This replay uses 10,000 CIFAR-10 test-split records at revision `0b2714987fa478483af9968de7c934580d0bb9a2`. The first 2,000 images fit a CPU classifier with one RGB spatial centroid per class. The remaining 8,000 images are decoded by the selector and scored using the cross-entropy of the predicted class distribution. Every evaluation row carries a synthetic 4 KiB text field. This is a workload comparison, with accuracy and GPU inference outside the measured scope. [CIFAR-10 source](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text)

All arms use the same Data-Juicer runtime at `dbff2b3bea7a96c33ab2de163f89c269deab060b`. The selector file is the only change between checkouts. The upstream file exactly matches the original comparison base of PR #1240. The previous and revised arms use the selector files from `e2c1f2b1fb1d9f1e628289fe9bb20748c4337846` and `d83a5283cd3044ca67bfa5cb229c4ef66286e324`.

## Reproduction

```sh
scratch=$(mktemp -d)
curl -L https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet -o "$scratch/cifar10-test.parquet"
selector=data_juicer/ops/selector/image_ohem_selector.py
for arm in upstream previous revised; do
    git worktree add --detach "$scratch/$arm" dbff2b3bea7a96c33ab2de163f89c269deab060b
done
git show e2c1f2b1fb1d9f1e628289fe9bb20748c4337846:"$selector" > "$scratch/previous/$selector"
git show d83a5283cd3044ca67bfa5cb229c4ef66286e324:"$selector" > "$scratch/revised/$selector"
python benchmarks/ohem/benchmark_ohem_images.py \
  --source "$scratch/cifar10-test.parquet" --checkouts "$scratch" --output "$scratch/results"
```

The benchmark runs the standard `tools/process_data.py` entry point in a fresh process for every session. It uses one CPU worker and a scoring batch size of 256. Each case starts with a warmup and runs three comparisons, rotating arm order and sharing the Parquet reader cache. Operator caching is disabled. Wall time includes startup, reading, decode, scoring, selection, and both JSONL exports. Operator time comes from the CLI log. The harness checks every retained ID and loss against the fixture reference and compares both export checksums across arms.

The first attempt stopped during the 99% warmup when the local temporary disk was full. The results use a complete rerun. At 99%, the revised selector was faster than the previous PR in both row orders, and the export stage was slower. The processing-through-export medians were within 35 ms of the previous version in both workloads. Most of the measured full-CLI difference came from time outside those two stages.

## Timings and output audit

Values are medians in seconds. The three values are upstream, previous PR, and revised PR.

| Input | Selector | Processing through export | Full CLI |
| --- | ---: | ---: | ---: |
| Native order, 50% | 1.335 / 1.323 / 1.312 | 1.686 / 1.631 / 1.553 | 4.523 / 5.984 / 4.393 |
| Native order, 99% | 1.371 / 1.566 / 1.416 | 1.951 / 1.985 / 1.999 | 5.301 / 5.374 / 5.981 |
| Reverse output order, 99% | 1.383 / 1.548 / 1.375 | 1.945 / 1.982 / 1.947 | 5.044 / 5.371 / 4.645 |

All 27 timed sessions matched retained IDs, losses, and both JSONL outputs within each workload.

[All per-run timings and hashes](image-cli-results.json)
