"""Generate the benchmark report from raw paired runs."""

import argparse
import json
from pathlib import Path
from statistics import median


def values(record, arm, stage, metric):
    return [trial[stage][metric] for trial in record[arm]]


def table(data):
    lines = [
        "| Workload | Input rows | End-to-end seconds | Driver peak MiB | Scoring seconds | Scoring peak MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("natural", "mixed-0.5m", "mixed-2m", "mixed-6m", "mixed-12m"):
        row = data[name]
        metrics = []
        for stage in ("cli", "kernel"):
            for field in ("seconds", "peak_mib"):
                metrics.append(" → ".join(f"{median(values(row, arm, stage, field)):.2f}"
                                          for arm in ("main", "candidate")))
        lines.append(f"| {name} | {row['input_rows']:,} | {' | '.join(metrics)} |")
    return "\n".join(lines)


def main(options):
    data = json.loads(options.results.read_bytes())
    rows = table(data)
    tree = json.loads(options.tree_results.read_bytes())["mixed-12m"]
    tree_peaks = [median(values(tree, arm, "cli", "tree_peak_mib")) for arm in ("main", "candidate")]
    tree_seconds = [median(values(tree, arm, "cli", "seconds")) for arm in ("main", "candidate")]
    text = f"""# Word repetition on long documents

The word repetition filter processes plain documents at or above 1 Mi characters
in 256 Ki character blocks, extending the boundary to the next delimiter when
necessary. It carries the last `rep_len - 1` words into the next block so each
cross-block n-gram is counted once.

Windows x64, Python 3.12.14, datasets 4.7.0, PyArrow 26.0.1, one standalone
worker. Baseline `66797faf55b76a1e1ac7531a303fbd65883c98c2`, candidate
`{options.candidate}`. Three paired fresh processes per workload and mode.
End-to-end includes process startup, recipe parsing, Parquet read, filtering,
Parquet export, and exit. Peak is the Windows process peak working set. Scoring
time isolates `compute_stats_batched` and `process_batched` after loading inputs.

{rows}

Three additional pairs at 12 Mi characters sampled the driver and its live
descendants every 50 ms. Peak summed working set was **{tree_peaks[0]:.2f} → {tree_peaks[1]:.2f} MiB**.
End-to-end time in these pairs was **{tree_seconds[0]:.2f} → {tree_seconds[1]:.2f} s**.
The sum can count shared pages in more than one process. Raw results are in
[process-tree-results.json](process-tree-results.json).

The natural workload is 8,192 CC-News texts from the pinned Parquet shard in the
replay script. Each mixed workload adds a long document constructed from the
same corpus with varying repetition, the first 32 natural texts, and a short
single-word row. The scored fields, retained IDs and their order matched in
all pairs. The full exported records also matched. The natural workload uses
the short input path. Workload timings are local to this single-worker run.

```powershell
python replay.py --operator word --main $mainCheckout --candidate $candidateCheckout --output $newRun
python check_export.py $newRun
```

The replay fetches the fixed CC-News prefix unless `--prefix` supplies the same
8,192 records in Parquet. Results, input hashes and all-score digests are in
[results.json](results.json). Complete Parquet digests are in
[export-verification.json](export-verification.json).
"""
    options.readme.write_text(text, encoding="utf-8")
    print(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("tree_results", type=Path)
    parser.add_argument("readme", type=Path)
    parser.add_argument("candidate")
    main(parser.parse_args())
