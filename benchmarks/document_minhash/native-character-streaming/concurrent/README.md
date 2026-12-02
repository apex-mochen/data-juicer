# Concurrent replay of streamed character MinHash

This replay compares Data-Juicer #1330 at `91d6985` with the oversized-character streaming kernel at `88f9fb0`. Each run starts eight local Windows Ray CPU slots and reads 1,024 rows in eight Parquet files. The ordinary mix has two copies of 384 original FineWeb documents and 128 disjoint 65,536-character excerpts from the pinned FineWeb sample. The outlier mix uses 120 excerpts of 65,536 characters and eight excerpts of 524,288 characters. It therefore sends 16 input rows through the new path.

Each workload includes one distinct-text MinHash collision. The two colliding documents share an input file, with the intended representative first. Each replay keeps all expected records and verifies their contents. A separate, untimed check compares every MinHash band for the 512 distinct records in each workload. The worker-side call traces capture batch size, duration, PID, and process working-set high-water mark.

All 12 measured runs had four overlapping hash actor calls. Within each workload, all six exports preserved the same 511 complete records in the same order. Both builds produced the same 4,096 band entries for the distinct documents in each workload.

| Workload | Input rows/s | Maximum hash actor peak, MiB | Process-tree RSS peak, MiB | Median hash batch time, s |
| --- | ---: | ---: | ---: | ---: |
| Ordinary mix | 91.34 → 90.85 (−0.5%) | 232.7 → 233.1 (+0.2%) | 3,587.6 → 3,586.2 (−0.04%) | 0.751 → 0.772 |
| With oversized outliers | 81.80 → 91.06 (+11.3%) | 298.9 → 236.0 (−21.0%) | 3,722.2 → 3,641.0 (−2.2%) | 1.146 → 0.754 |

Before → after. Three paired runs per workload. Throughput and peaks are medians across runs. Hash batch time is the median across 24 actor calls per arm. [Per-run results and actor traces](results.json)

The ordinary mix checks routing overhead when no document is eligible for streaming. Session throughput includes Ray startup, the Parquet-to-Parquet Data-Juicer recipe, and shutdown. Actor peak is the largest hash actor working-set high-water mark per run. Process-tree RSS sums the sampled resident set of the driver and its descendants, including shared pages as seen by each process. The 25 ms sample interval can miss short peaks.

An exploratory outlier run placed the colliding pair in different Parquet files. Either member could survive across runs, consistent with the existing minimum-UID policy under Ray scheduling. Both builds produced identical band digests on the same source. The measured fixture places these two rows together. One ordinary pair was rerun after the baseline Ray node stopped responding during startup, before processing any data.

## Reproduce

Use the same environment, native builds, and pinned FineWeb Parquet file as the [single-actor replay](../README.md). Run the following from a fresh output directory. Use separate checkouts for both arms and keep the Ray temp directory until collection completes.

```powershell
$trees = @{ before = "E:/replay/before"; after = "E:/replay/after" }
$source = "E:/replay/fineweb.parquet"
$scripts = "E:/replay/benchmarks/document_minhash/native-character-streaming/concurrent"
$output = "E:/replay/concurrent-output"
New-Item -ItemType Directory -Force "$output/tmp" | Out-Null
$env:TEMP = "$output/tmp"
$env:TMP = $env:TEMP
$env:RAY_TMPDIR = $env:TEMP
$env:RAY_USAGE_STATS_ENABLED = "0"
$env:RAY_DEDUP_LOGS = "0"
foreach ($workload in "ordinary", "outliers") {
    for ($pair = 1; $pair -le 3; $pair++) {
        $arms = if ($pair % 2) { "before", "after" } else { "after", "before" }
        foreach ($arm in $arms) {
            Set-Location $trees[$arm]
            $env:PYTHONPATH = $trees[$arm]
            $name = "$workload-$pair-$arm"
            python "$scripts/replay.py" $source "$output/$name" $workload *> "$output/$name.log"
            if ($LASTEXITCODE -ne 0) { throw "Replay failed at $name" }
        }
    }
}
foreach ($workload in "ordinary", "outliers") {
    foreach ($arm in "before", "after") {
        Set-Location $trees[$arm]
        $env:PYTHONPATH = $trees[$arm]
        python "$scripts/signature_oracle.py" "$output/$workload-1-before/inputs" |
            Set-Content -Encoding utf8 "$output/signature-$workload-$arm.json"
        if ($LASTEXITCODE -ne 0) { throw "Signature replay failed for $workload/$arm" }
    }
}
python "$scripts/collect.py" $output "$output/results.json"
```

Codex executed the benchmark and signature comparison.
