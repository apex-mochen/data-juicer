# Native Ray MinHash shingle batching on main

This replay compares Data-Juicer main `00191e72e41b3e9ad58698d8ae563b9078c32dfc` with the independent candidate `91d698516f7423e8119bf550d6af105a8cfe1a22`. The same native extensions built from the pinned main sources ran in both checkouts. The candidate batches materialized shingles to an estimated 8 MiB working size before calling native MinHash. It keeps all band pairs, preserves contiguous UIDs, and still makes one aggregator call per Arrow input batch. A single document can exceed the target and is hashed in full.

## Workload and measurements

The short workload uses 128 unmodified FineWeb documents from the pinned source. The medium and long workloads take 128 disjoint 16,384- and 65,536-character windows of the joined FineWeb text. Each end-to-end run writes two identical input shards so that all 128 documents occur twice. Each condition uses a fresh one-node, four-CPU Ray runtime. Each workload has three alternating A/B pairs, with read-to-Parquet publication through the standard Data-Juicer recipe. Session time includes cluster start and shutdown and excludes preparation of the input and verification of the output. Actor peak working set comes from the Windows lifetime high-water mark observed after each native hash call.

All recipe outputs are compared in canonical ID order and in actual Parquet read order. The isolated run feeds 128 distinct documents directly into a single Arrow batch and calls the same C++ kernel and tokenizer. Its process peak also includes Python and input preparation. The isolated collector checks all band keys, partitions and UIDs.

## Results

| Workload | Hash actor peak MiB, main → candidate | Session input rows/s, main → candidate | Isolated process peak MiB, main → candidate | Isolated hash s, main → candidate |
| --- | ---: | ---: | ---: | ---: |
| Unchanged FineWeb documents | 236.8 → 215.5 | 31.74 → 31.83 | 223.0 → 201.7 | 0.0971 → 0.0952 |
| 16,384 characters per document | 384.3 → 229.2 | 28.62 → 28.88 | 429.2 → 364.2 | 0.5271 → 0.5411 |
| 65,536 characters per document | 931.4 → 274.1 | 20.91 → 21.03 | 972.9 → 410.1 | 2.2700 → 2.4826 |

Each recipe sent two 128-row batches to the hash actor in both arms. At 65,536 characters, median actor peak fell 70.6%. Full-session throughput for the three longest pairs changed by +0.4%, −2.2%, and +0.6%. The isolated large-batch hash time increased 9.4%. These paired timings show the memory trade-off in the tested setup.

All 18 recipe exports retained 128 complete records. Each workload's ordered and ID-sorted output digests matched across every run. Each of the 18 isolated runs produced the same 1,024 band tuples as its corresponding control. The regression forces a kernel split and verifies full band equality and contiguous UIDs above 2^62, including empty shingle lists, multibyte text and duplicates. It reproduces the single-kernel-call behavior on main. The three focused native tests passed on Ray 2.51.0 and 2.52.0. [Raw per-run data](results.json)

## Reproduce

Use Python 3.12.14, Ray 2.52.0, pandas 2.3.3, PyArrow 26.0.1, NumPy 2.2.6 and psutil on Windows. The measured native build used MinGW-w64 GCC 16.2.0, Cython 3.3.2 and pybind11 3.1.0. Build the native extensions from each checkout. The candidate changes Python only so both runs can use the same build from the pinned main sources. Generate the pinned input using the [FineWeb sample builder](https://github.com/apex-mochen/stem-data-lab/blob/46e8b3aedc1db053100d7b0bccb94540681485ad/experiments/ray-data-expression-bundling/prepare_fineweb.py). The replay verifies its SHA-256 before running.

```powershell
$trees = @{ before = "E:/replay/before"; after = "E:/replay/after" }
$source = "E:/replay/fineweb.parquet"
$scripts = "E:/replay/benchmarks/document_minhash/native-shingle-batches-main"
$output = "E:/replay/measurement"
$runtime = "$output/tmp"
New-Item -ItemType Directory -Force $runtime | Out-Null
$env:TEMP = $runtime
$env:TMP = $runtime
$env:RAY_TMPDIR = $runtime
$env:RAY_USAGE_STATS_ENABLED = "0"
foreach ($mode in "full", "isolated") {
    $prefix = if ($mode -eq "full") { "full2" } else { "iso2" }
    foreach ($workload in "short", "medium", "long") {
        for ($pair = 1; $pair -le 3; $pair++) {
            $arms = if ($pair % 2) { "before", "after" } else { "after", "before" }
            foreach ($arm in $arms) {
                $env:PYTHONPATH = $trees[$arm]
                Set-Location $trees[$arm]
                $name = "$prefix-$workload-$pair-$arm"
                python "$scripts/replay.py" $source "$output/$name" $mode $workload *> "$output/$name.log"
                if ($LASTEXITCODE -ne 0) { throw "Replay failed at $name" }
            }
        }
    }
}
python "$scripts/collect.py" $output "$output/results.json"
```

Codex ran the benchmark and tests. The peak is per hashing worker and the measurements cover the character tokenizer on a single Windows host.

## Word-tokenizer checks

The same long FineWeb workload extends to both native punctuation and whitespace tokenization. [Paired end-to-end results and band parity](tokenizers/README.md).

## SentencePiece integration

The UTF-8 fix and 8 MiB batches were tested together on the same long FineWeb evaluation shards with a model trained on held-out CC-News data. [Paired results, full band digests, and replay](sentencepiece/README.md).
