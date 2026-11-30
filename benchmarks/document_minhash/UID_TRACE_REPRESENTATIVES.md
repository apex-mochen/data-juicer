# UID MinHash trace representative lookup

The standalone UID MinHash operator retains the smallest UID in each duplicate cluster. When tracing is enabled, it also needs the original row positions for the retained records whose duplicates are sampled. The experimental implementation uses Arrow to look up positions for the sampled UIDs and keeps the existing lookup for indexed rows, custom formatting, or a budget that can cover all clusters. The benchmark compares this change on top of the same integrated #1283, #1309, and #1310 code.

| Workload | Runs per revision | Scope | Wall time, baseline → experiment | Peak RSS, baseline → experiment |
| --- | ---: | --- | ---: | ---: |
| 2,000,000 prehashed rows, 1,000,000 duplicate pairs, 319 traces | 3 | Selection and trace sampling | 1.140 → 1.075 s | 579.21 → 538.57 MiB |
| 16,384 prehashed rows, 8,192 duplicate pairs, 8,192 traces | 2 | Selection and trace sampling | 0.0545 → 0.0536 s | 187.10 → 187.48 MiB |
| 1,000,000 multilingual rows, 46,952 retained rows, 319 traces | 3 | Default standalone CLI, from process startup through JSONL export and exit | 31.271 → 31.529 s | 1,752.51 → 1,752.78 MiB |

All figures are medians. The probes sample the worker's RSS during selection, and the CLI samples the sum of process-tree RSS. The CLI used two workers and a fresh reader cache for each run. Its median throughput was 31,978 → 31,717 rows/s, with 0.892 → 0.968 s spent on trace sampling and selection. The isolated stress test saves 40.64 MiB during selection at one million duplicate clusters. The CLI workload shows essentially the same whole-job peak RSS and 0.8% lower median throughput. The Arrow lookup remains an experimental branch for workloads with many more duplicate clusters.

All CLI runs produced byte-identical JSONL exports, including the retained record order and all 319 traces. The two prehashed probes checked retained IDs and trace order against the fixture oracle and across revisions. Seven tests passed through the standalone runner. The targeted suites passed 46 tests with Datasets 4.7.0 and 74 tests on the integrated tree with Datasets 4.8.4. The added regression test covers unsigned UIDs larger than 2^63 and the positions of representatives on both sides of their earlier or later duplicates.

## Reproduce

Use one Python environment for both revisions. The recorded runs used Windows 11, a Core i9-14900HX, Python 3.12.14, NumPy 2.2.6, Datasets 4.8.4, PyArrow 26.0.1, and psutil 7.2.2. Use the integrated baseline `39300e269fd72a2de54f83063ed34a5456208bc7` and experiment `ae66f92f2553a6f6ef2a9c7f1e25107f4ac63cc7`. The experimental patch on the upstream PR head is also available as commit `66d02f1a27c607fd1ac4d8769f621d419a2c0741`. [Integrated comparison](https://github.com/apex-mochen/data-juicer/compare/39300e269fd72a2de54f83063ed34a5456208bc7...ae66f92f2553a6f6ef2a9c7f1e25107f4ac63cc7) · [Experimental patch](https://github.com/apex-mochen/data-juicer/commit/66d02f1a27c607fd1ac4d8769f621d419a2c0741)

```bash
python benchmarks/document_minhash/probe_standalone_minhash_sparse_selection.py \
  --before ../baseline --after ../experiment --output ./uid-trace-sampled \
  --variant uid --rows 2000000 --collisions 1000000 --trace-limit 319 --pairs 3

python benchmarks/document_minhash/probe_standalone_minhash_sparse_selection.py \
  --before ../baseline --after ../experiment --output ./uid-trace-complete \
  --variant uid --rows 16384 --collisions 8192 --trace-limit 8192 --pairs 2
```

The CLI workload uses the public corpus inputs pinned in the [input preparation instructions](README.md#prepare-inputs). It takes 50,000 distinct real texts, repeats them 20 times in separate blocks, and assigns descending sparse UIDs. It uses 10-character shingles, 128 MinHash permutations, and a 0.7 Jaccard threshold. The repetition controls the duplicate frequency, and MinHash can also merge similar texts into the same cluster.

```bash
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py \
  --before ../baseline --after ../experiment --output ./uid-trace-cli \
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet \
  --documents 50000 --copies 20 --order separated --with-uid \
  --workers 2 --pairs 3 --trace-num 319 --fresh-reader-cache
```

See [per-run measurements and output fingerprints](results-uid-trace-representatives.json). In the saved probe results, the full trace-pair arrays are represented by their count and SHA-256 over compact JSON. The probe itself compares the full arrays before writing its report.
