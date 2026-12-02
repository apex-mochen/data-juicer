# Batch shingle materialization in native Ray MinHash

[Data-Juicer's operator memory tracker](https://github.com/datajuicer/data-juicer/issues/1031) calls for paired peak-memory and throughput measurements across input sizes. This experiment starts from the integrated native MinHash checkout `868b2e9`, which includes upstream main `00191e7`. The candidate `12a98d3` flushes pending shingles to the C++ kernel as their estimated working size approaches 8 MiB. It retains the existing Arrow-batch scope for duplicate detection and makes one aggregator call per input batch.

The estimate includes the shingle byte lengths and an allowance per token object. Each document is fully shingled; a single large document may exceed the target. The local process working set also includes Arrow data, output band pairs, the decoded text tile and the Python runtime.

## End-to-end recipe

Each recipe read and exported two Parquet input shards. Each shard contained the same 128 documents, so each run hashed a 256-row input and kept 128 complete records. The short workload used the first 128 unchanged FineWeb documents in the pinned fixture. The other two split the joined FineWeb text into disjoint 16,384- and 65,536-character windows. Each workload ran three pairs in alternating order with a fresh four-slot Ray cluster on one Windows host. For each session, the table reports the maximum lifetime working set from the hash actor across all its batches. The reported throughput includes cluster startup, the recipe through Parquet write, and cluster shutdown. Input preparation and result verification were outside the timed interval.

| Text workload | Actor peak working set (MiB), before → after | Full-session input rows/s, before → after |
| --- | ---: | ---: |
| Unchanged FineWeb documents | 210.6 → 210.4 | 32.60 → 32.06 |
| 16,384 characters per document | 247.6 → 216.0 | 32.53 → 31.44 |
| 65,536 characters per document | 303.0 → 228.9 | 25.47 → 24.95 |

The longest workload reduced actor peak working set by 24.4% and measured 2.0% lower median full-session throughput. All 18 recipe runs retained the expected 128 distinct IDs. All fields matched the source records, and within each workload the full ordered export digest matched in all six runs.

## Isolated kernel

The isolated process fed the same 128 distinct documents into one Arrow batch. It ran the real native kernel with a local collector replacing the Ray aggregator. The measurement includes process and fixture setup in the working-set peak. The clock starts just before the hash call.

| Text workload | Process peak (MiB), before → after | Hash call (s), before → after |
| --- | ---: | ---: |
| Unchanged FineWeb documents | 223.3 → 202.8 | 0.0496 → 0.0484 |
| 16,384 characters per document | 430.1 → 367.9 | 0.2763 → 0.2379 |
| 65,536 characters per document | 973.1 → 409.5 | 1.1917 → 1.2390 |

All 18 isolated runs matched the complete band-pair digest for their workload. Ten native Ray regression cases passed, including a forced small budget across a duplicate that appears after its anchor's shingles have already been sent to the kernel. The check verifies complete bands, duplicate links and a single aggregation call. [Run receipts and per-batch timings](results.json)

## Reproduce

Use Python 3.12.14, Ray 2.52.0, pandas 2.3.3, PyArrow 26.0.1, NumPy 2.2.6 and psutil on Windows. Build the native extensions for each checkout. Create the input using the [pinned FineWeb sample builder](https://github.com/apex-mochen/stem-data-lab/blob/46e8b3aedc1db053100d7b0bccb94540681485ad/experiments/ray-data-expression-bundling/prepare_fineweb.py). Set the absolute checkout paths in `$trees` and ensure each checkout's modules are on the corresponding Python path. The script invokes the normal `tools/process_data.py` entry point from that checkout and instruments the actor only to capture peak working set and batch timing.

```powershell
$trees = @{ before = "E:/replay/before"; after = "E:/replay/after" }
$source = "E:/replay/fineweb.parquet"
$scripts = "E:/replay/benchmarks/document_minhash/native-shingle-batches"
$output = "E:/replay/measurement"
New-Item -ItemType Directory -Force $output | Out-Null
$env:RAY_TMPDIR = $output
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

Codex ran the experiment and its tests locally. Distributed memory outside the hash actor and other tokenizers were outside the performance workload.
