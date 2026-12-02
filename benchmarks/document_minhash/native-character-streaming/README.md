# Streaming MinHash for oversized character-tokenized documents

This experiment compares the [native shingle batching change](https://github.com/datajuicer/data-juicer/pull/1330) at `91d6985` with the streaming follow-up. The batching change lowers simultaneous allocations across documents. The follow-up handles a character-tokenized document of at least 131,072 code points by hashing a rolling UTF-8 window directly in the native kernel. It updates the existing permutation minima and retains the current window-boundary convention and band encoding. A fixed-size cache avoids recomputing permutation minima for recently seen hashes.

The worker retains the current document, a 512 KiB hash cache, permutation minima, and accumulated band pairs. It still produces one aggregator submission per Arrow batch. Space, punctuation and SentencePiece tokenization continue through their existing code paths.

## Comparison

Both workloads comprise 32 distinct documents from a pinned FineWeb sample. Start with 32 original documents and replace eight with 524,288-character documents. For the varied workload, the replacements are disjoint windows of the combined FineWeb text. For the repetitive workload, the replacements are length-matched repetitions of their original text. Each full run writes two identical Parquet input files, yielding 64 input rows. Each isolated run reads one already prepared 32-row Parquet file in a fresh process.

Each workload ran three alternating pairs per mode. Full-session throughput includes Ray startup and shutdown and ends with the complete Parquet export. The actor peak is the Windows working-set high-water mark measured after native hash calls. Isolated hash time excludes model construction and input preparation. The isolated receipt includes both the high-water mark before hashing and the final process peak.

| Workload | Input rows/s before → after | Hash actor peak MiB before → after | Isolated hash seconds before → after | Isolated peak MiB before → after |
| --- | ---: | ---: | ---: | ---: |
| Varied | 6.05 → 8.11 (+34.1%) | 284.9 → 246.9 (−13.4%) | 1.462 → 0.142 | 260.0 → 217.5 |
| Repetitive | 7.00 → 8.48 (+21.2%) | 263.9 → 250.3 (−5.2%) | 0.789 → 0.029 | 223.6 → 211.0 |

These are the medians of three runs per arm. All 12 full runs retained the expected 32 rows. Both the ordered and order-independent row digests matched within each workload. All 12 isolated runs matched the full 256-band digest within each workload. The native deduplicator test file passed four tests, including 272 differential Unicode and window-boundary cases against the legacy path.

## Reproduce

Use Python 3.12.14, Ray 2.52.0, PyArrow 26.0.1, pandas 2.3.3 and NumPy 2.2.6 on Windows. Build the native extensions for each checkout. The measured extensions used MinGW-w64 GCC 16.2.0, Cython 3.3.2 and pybind11 3.1.0. Generate the pinned input with the [FineWeb sample builder](https://github.com/apex-mochen/stem-data-lab/blob/46e8b3aedc1db053100d7b0bccb94540681485ad/experiments/ray-data-expression-bundling/prepare_fineweb.py).

```powershell
$trees = @{ before = "E:/replay/before"; after = "E:/replay/after" }
$source = "E:/replay/fineweb.parquet"
$scripts = "E:/replay/benchmarks/document_minhash/native-character-streaming"
$output = "E:/replay/measurements"
New-Item -ItemType Directory -Force "$output/tmp" | Out-Null
$env:TEMP = "$output/tmp"
$env:TMP = $env:TEMP
$env:RAY_TMPDIR = $env:TEMP
$env:RAY_USAGE_STATS_ENABLED = "0"
foreach ($mode in "full", "isolated") {
    $prefix = if ($mode -eq "full") { "full2" } else { "iso2" }
    foreach ($workload in "varied", "repeated") {
        $fixtureFlag = if ($mode -eq "isolated") {
            @("--fixture", "$output/full2-$workload-1-before/inputs/fineweb-0.parquet")
        } else { @() }
        for ($pair = 1; $pair -le 3; $pair++) {
            $arms = if ($pair % 2) { "before", "after" } else { "after", "before" }
            foreach ($arm in $arms) {
                $env:PYTHONPATH = $trees[$arm]
                Set-Location $trees[$arm]
                $name = "$prefix-$workload-$pair-$arm"
                python "$scripts/replay.py" $source "$output/$name" $mode $workload @fixtureFlag *> "$output/$name.log"
                if ($LASTEXITCODE -ne 0) { throw "Replay failed at $name" }
            }
        }
    }
}
python "$scripts/collect.py" $output "$output/results.json"
```

Codex executed the experiment and the native regression tests. The measurements cover the character tokenizer on a single Windows host.
