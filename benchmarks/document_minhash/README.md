# Document MinHash benchmarks for Data-Juicer #1283

The benchmark runs the default Data-Juicer executor in fresh subprocesses with identical Parquet inputs and compares the exported dataset and duplicate traces byte for byte. It includes process startup, dataset loading, character MinHash, clustering, tracing and JSONL export. Peak RSS is the sampled sum for the process tree. The phase times are derived from executor log messages.

## Prepare inputs

Use the pinned QQP validation Parquet, GSM8K training JSONL and Chinese PAWS-X training Parquet. The script joins each pair with a newline, assigns an ID from the source row ordinal and shuffles the mixed corpus with seed 29. It benchmarks the first quarter of each source and the full mixture. No synthetic repeats are inserted. [QQP validation](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet) · [GSM8K training](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [PAWS-X Chinese training](https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/4cd8187c404bda33cb1f62b49b001115862acf37/zh/train-00000-of-00001.parquet?download=true)

Use one Data-Juicer Python environment for both checkouts with PyArrow and psutil available. The recorded runs used Python 3.12.14 and Datasets 4.7.0 on Windows. Use baseline `0bb106602bd621e4f84f280580a5a494ca407bc6` and the candidate revision in `results-quarter.json`.

```bash
python benchmarks/document_minhash/benchmark_multilingual.py \
  --before ../baseline --after ../candidate --output ./minhash-quarter-run \
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet \
  --workers 4 --pairs 2 --workloads quarter
```

Run the same command with `--output ./minhash-full-run --workers 2 --workloads full` for the full corpus and its recorded worker configuration.

The cache comparison runs two jobs per version against the same quarter-scale input. The work directories differ across jobs and each version uses its own Hugging Face cache. Use the original PR head `835652beb44a6000c096636a201e5c71f4446b01` for `--before` and the candidate revision in `results-cache.json` for `--after`.

```bash
python benchmarks/document_minhash/benchmark_warm_cache.py \
  --before ../original-pr --after ../candidate \
  --input ./minhash-quarter-run/quarter/input.parquet --output ./minhash-cache-run --workers 2
```

Both runners write detailed `benchmark.json` reports. Keep the run directories local because the generated Parquet and trace files contain source text.

## CPU MinHash permutation workspace

The CPU MinHash implementations reuse their unsigned 64-bit multiplication buffer for addition and remainder, then narrow to 32 bits before taking each permutation's minimum. The stored standalone band representation and the Ray band keys retain their original types.

Use the 35,189-row query Parquet from the [contamination input preparation](https://github.com/apex-mochen/data-juicer/blob/6fefd8554be52fd6968a34f97c35448657701bab/benchmarks/contamination_ngram/README.md#reproduce-the-input). The group size of one uses it directly. The other cases join consecutive records of the same source in groups of up to 32 or 128 and add an exact copy of every nineteenth grouped record, each with a distinct ID. These cases model longer inputs and provide known duplicates for comparing trace output.

```bash
python benchmarks/document_minhash/benchmark_permutation.py \
  --before ../main-0bb1066 --after ../minhash-workspace-cc01fff \
  --input ./contamination-run/input.parquet --output ./minhash-workspace-run \
  --workers 2 --pairs 3 --groups 1 32 128
```

Each run includes default CLI startup, input loading, CPU hashing, clustering, duplicate tracing, JSONL export, and worker shutdown. The table shows medians for wall time and the maximum sampled process-tree RSS. Each pair used fresh processes and alternated the order of the two revisions. The test system ran Windows with Python 3.12.14, NumPy 2.2.6, Datasets 4.8.4, and PyArrow 26.0.1.

| Input rows | Median characters | Wall time before and after | Throughput before and after | Peak RSS before and after |
| ---: | ---: | ---: | ---: | ---: |
| 35,189 | 99 | 17.166 and 16.991 s | 2,050 and 2,071 rows/s | 1,262 and 1,242 MiB |
| 1,159 | 3,396 | 14.318 and 12.034 s | 80.9 and 96.3 rows/s | 951 and 917 MiB |
| 292 | 12,647 | 12.398 and 11.873 s | 23.6 and 24.6 rows/s | 957 and 914 MiB |

The time from processing start to clustering fell from 7.621 to 6.490 s for 3,396-character inputs and from 7.255 to 6.351 s for 12,647-character inputs. All retained output and trace files were byte identical within each workload. The short-input wall time was effectively flat. [Session measurements and file digests](results-permutation-workspace.json)

The Ray replay uses the same group-of-32 Parquet input. It assigns a stable integer UID to each input position and starts a local four-CPU Ray cluster with two union-find actors. The measurement includes Ray startup, the CPU MinHash operator, the merge, retained JSONL output, and cluster shutdown.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../minhash-workspace-cc01fff \
  --input ./minhash-workspace-run/group-32/input.parquet --output ./ray-workspace-run --pairs 3
```

In three alternating pairs on Ray 2.52.0, median wall time fell from 13.120 to 12.539 s and the operator's measured MinHash phase fell from 6.803 to 6.171 s. Peak sampled process-tree RSS was about 2,974 MiB on both revisions. All six retained exports contained 1,101 records in the same order with identical file digests. [Ray session measurements](results-ray-permutation-workspace.json)

## Reuse the Ray stable-UID input after hashing

The stable-UID operator filters the materialized rows that populated the union-find actors. This lets the filter read the same version of each record. On the original version, the filter executes the upstream data transformations a second time.

Use the same 35,189-row query Parquet as above. To reproduce the plain case, run the Ray benchmark with `--input ./contamination-run/input.parquet --pairs 3`. The HTML case adds `--clean-html`, which wraps the original words in escaped markup and adds Data-Juicer's HTML cleaner as an upstream Ray transformation. Use baseline `0bb1066`, candidate `a650518`, a fresh output directory for each workload, and the same environment in both arms. The recorded runs use Ray 2.52.0, Selectolax 0.3.30, Python 3.12.14, and four local CPUs with two union-find actors.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../minhash-snapshot-a650518 \
  --input ./contamination-run/input.parquet --output ./snapshot-html \
  --pairs 3 --object-store-mib 256 --clean-html
```

| Input with 256 MiB object store | Median total session | Median filter consumption | Peak sampled process-tree RSS |
| --- | ---: | ---: | ---: |
| Plain Parquet | 11.675 to 11.629 s | 0.241 to 0.164 s | 2,992 to 2,997 MiB |
| HTML cleanup | 12.086 to 11.553 s | 0.672 to 0.266 s | 3,050 to 3,031 MiB |

Total time includes cluster launch, input reading, the MinHash and merge stages, filtering, JSONL export, and shutdown. Filter consumption begins after the operator returns its lazy result and ends when the result is in the driver. Peaks are the maxima across runs. All twelve exports matched byte for byte, with 33,305 retained rows each. [Ray session measurements](results-ray-stable-uid-snapshot.json)

For an object-spilling replay, use the first 8,192 query records and add a deterministic 16 KiB text attachment to each. The runner retains the attachments in the output and compares the entire JSONL file across revisions.

```python
from base64 import b64encode
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq

rows = pq.read_table("contamination-run/input.parquet").slice(0, 8192)
random = Random(421)
attachments = pa.array([
    b64encode(random.randbytes(12 * 1024)).decode("ascii") for _ in range(len(rows))
])
pq.write_table(rows.append_column("attachment", attachments), "snapshot-wide-input.parquet", row_group_size=256)
```

Run the same command with `--input ./snapshot-wide-input.parquet --output ./snapshot-spill --object-store-mib 96`. Each arm uses the same Parquet input and the same 96 MiB object-store configuration.

Across three paired runs, median session time fell from 22.102 to 18.851 s and median filter consumption fell from 4.790 to 1.739 s. The last cumulative spill report in the Raylet logs had a median of 3,043 MiB before and 2,249 MiB after. Maximum sampled process-tree RSS fell from 5,033 to 4,905 MiB. All six exports had the same 8,069 retained rows, attachment bytes, and order. [Per-run timings, spill observations, and output digests](results-ray-stable-uid-snapshot.json)

## Replay both Ray CPU MinHash changes together

The four revisions are upstream main `0bb1066`, permutation workspace reuse from #1291 `cc01fff`, stable-UID snapshot reuse from #1292 `a650518`, and their combination `08d3e34`. Each round runs every revision in a fresh four-CPU Ray session and rotates its launch position. HTML cleaning runs upstream, with the object store limited to 96 MiB. [Combined checkout](https://github.com/apex-mochen/data-juicer/commit/08d3e340a6d162d13417236479ef5e59e6800863)

Start with `group-32/input.parquet` from the permutation workspace benchmark above. This input has 1,159 long records, comprising 1,101 distinct texts and 58 injected exact copies. Add seeded 32 KiB attachments and generate an independent expected export. The oracle keeps the first occurrence of each text, whose record has the smallest assigned UID. It compares the full exported records, including the attachments and order.

The first pilot used 128 KiB attachments. It stopped on the main revision when the Windows Raylet reported `CreateFileMapping` error 1450 during materialization. The measured workload uses 32 KiB attachments with the same 96 MiB object-store limit.

```python
import json
from base64 import b64encode
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq

source = pq.read_table("minhash-workspace-run/group-32/input.parquet")
random = Random(421)
source = source.append_column("attachment", pa.array([
    b64encode(random.randbytes(24 * 1024)).decode("ascii") for _ in range(len(source))
]))
pq.write_table(source, "long-with-attachments.parquet", row_group_size=256)
seen = set()
with open("expected-retained.jsonl", "w", encoding="utf-8", newline="\n") as target:
    for batch in source.to_batches(max_chunksize=128):
        for row in batch.to_pylist():
            if row["text"] in seen:
                continue
            seen.add(row["text"])
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=target)
```

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --variant permutation ../minhash-workspace-cc01fff \
  --variant snapshot ../minhash-snapshot-a650518 --after ../minhash-combined-08d3e34 \
  --input ./long-with-attachments.parquet --expected-export ./expected-retained.jsonl \
  --output ./combined-ray-run --object-store-mib 96 --clean-html --pairs 4
```

| Revision | Median total session | Median MinHash phase | Median filter consumption | Peak sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| Main | 21.512 s | 11.667 s | 3.243 s | 4,715 MiB |
| #1291 | 19.912 s | 10.158 s | 3.189 s | 4,700 MiB |
| #1292 | 18.112 s | 11.096 s | 0.412 s | 4,619 MiB |
| Both | 16.708 s | 9.688 s | 0.407 s | 4,607 MiB |

The combined revision finished ahead of main in all four rounds and lifted median end-to-end throughput by 28.8%. All sixteen exports matched the independent expected file byte for byte, including record order and attachment data. The combined checkout passed 31 focused Python tests covering signature parity, Ray union-find, and stable-UID snapshot reuse. [Per-run timings and expected export digest](results-ray-combined-minhash.json)

## Bound the Ray CPU shingle workspace

The CPU path yields encoded shingles and deduplicates them in bounded groups. Each group's hashes feed the existing 8 MiB permutation tiles. The character tokenizer streams its windows directly. The word-based tokenizers still use their existing token sequences. The buffer trades repeated hashing across groups for a smaller peak working set on documents with many distinct shingles.

Use baseline `0bb1066`, candidate `e54cf27`, and the 35,189-row query Parquet from the [contamination input preparation](https://github.com/apex-mochen/data-juicer/blob/6fefd8554be52fd6968a34f97c35448657701bab/benchmarks/contamination_ngram/README.md#reproduce-the-input). The local worker benchmark concatenates the text column, takes prefixes of several sizes, and adds one document formed from a repeated 512-character prefix. It calls the production `calc_minhash` method in fresh processes and captures the exact band messages at the actor boundary. The timer covers the hash call, and the peak working set covers the entire process, including startup.

```bash
python benchmarks/document_minhash/benchmark_ray_shingles.py \
  --before ../main-0bb1066 --after ../streamed-ray-e54cf27 \
  --input ./contamination-run/input.parquet --output ./shingle-workspace --pairs 3
```

The distributed control runs use the same Ray benchmark entry point as the earlier comparisons. The short case uses the 35,189 query rows directly. For the 262,144-character workload, join the same text column with two newlines, take the first twelve consecutive slices, and append copies of documents 0, 3, 6, and 9. Each original row has a `text` field and an `id` such as `document-0`. A copy appends `:copy` to the ID. Write one Parquet row group per row. The expected output is the original twelve documents in input order, serialized as sorted-key UTF-8 JSONL with newline line endings.

For the 2,097,152-character workload, use the first two slices of that size and append a copy of document 0. The expected output contains the two original rows. Use the corresponding input and expected output paths in this command.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../streamed-ray-e54cf27 \
  --input ./long.parquet --expected-export ./expected.jsonl \
  --output ./streamed-ray-long --object-store-mib 256 --pairs 3
```

| Worker workload | Median peak working set before and after | Median hash call before and after |
| --- | ---: | ---: |
| 65,536 mixed characters | 233.3 to 233.0 MiB | 0.102 to 0.104 s |
| 524,288 mixed characters | 270.6 to 264.5 MiB | 0.785 to 0.817 s |
| 2,097,152 mixed characters | 385.6 to 279.9 MiB | 2.937 to 3.500 s |
| 2,097,152 repetitive characters | 238.2 to 238.5 MiB | 0.241 to 0.261 s |

| Ray workload | Median full session before and after | Maximum sampled process-tree RSS before and after |
| --- | ---: | ---: |
| 35,189 original query rows | 11.566 to 11.547 s | 2,998 to 2,948 MiB |
| 16 rows of 262,144 characters | 11.354 to 10.991 s | 3,037 to 3,120 MiB |
| 3 rows of 2,097,152 characters | 14.585 to 16.262 s | 2,832 to 2,694 MiB |

Every worker profile produced identical actor band messages across all runs. Each Ray export matched its control byte for byte. The long-document runs also matched the independent expected exports of twelve and two original rows, respectively. The first very-long Ray replay stopped on a Windows Raylet startup assertion. The table uses the subsequent complete replay with the same configuration. [Per-run measurements and output digests](results-ray-streamed-shingles.json)

The integration branch resolves the overlapping reduction hunk with #1291 and includes the snapshot fix from #1292. It passed 34 focused Python tests. One additional very-long pair compared the previous two-patch checkout with the three-patch checkout. Peak sampled process-tree RSS was 2,891 to 2,602 MiB, and runtime was 13.768 to 15.202 s. Both exports matched the independently generated two-row result. [Integration checkout](https://github.com/apex-mochen/data-juicer/commit/c8a89e079b98d95c8f2f1fc683757c1f0008de47)

## Reuse exact digests across shingle groups

The first streamed version hashes unique shingles within each group. On the 2,097,152-character mixed document it emits roughly 1.65 million digests, with about 315,000 redundant entries across groups. A fixed table holds recent uint32 digests and skips permutation work on exact table hits. Slot collisions can evict prior entries and lead to extra work. Hashes equal to zero are always processed. The table is allocated on the second group, uses 4 MiB, and is paired with a 4 MiB permutation tile budget.

```bash
python benchmarks/document_minhash/benchmark_ray_shingles.py \
  --before ../streamed-ray-e54cf27 --after ../streamed-ray-80a9f60 \
  --input ./contamination-run/input.parquet --output ./digest-reuse-worker \
  --sizes 524288 2097152 --pairs 3
```

For the full Ray comparison, prepare the three-row 2,097,152-character fixture and the two-row expected export from the previous section. Main, the initial streamed version and the digest-table version run in rotating order. A separate two-arm replay uses the original 35,189 short records.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --variant streamed ../streamed-ray-e54cf27 \
  --after ../streamed-ray-80a9f60 --input ./very-long.parquet \
  --expected-export ./very-long-expected.jsonl --output ./digest-reuse-long \
  --object-store-mib 256 --pairs 3
```

| Worker workload | Initial and updated working set | Initial and updated hash call |
| --- | ---: | ---: |
| 524,288 mixed characters | 264.5 and 260.4 MiB | 0.830 and 0.798 s |
| 2,097,152 mixed characters | 279.8 and 278.7 MiB | 3.570 and 3.294 s |
| 2,097,152 repetitive characters | 238.3 and 238.6 MiB | 0.255 and 0.256 s |

Every worker run produced the same actor messages, including their band bytes, destinations and record IDs.

| Ray full session, three 2,097,152-character rows | Median wall time | Input rows/s | Median MinHash stage | Max sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| Main, `0bb1066` | 14.453 s | 0.208 | 8.173 s | 2,824.7 MiB |
| Initial streaming, `e54cf27` | 15.857 s | 0.189 | 9.411 s | 2,695.5 MiB |
| Streaming with digest reuse, `80a9f60` | 15.529 s | 0.193 | 9.149 s | 2,612.1 MiB |

All nine successful sessions retained the same two rows in the same order, matching the independent expected export byte for byte. A lost Windows Ray GCS connection interrupted one initial-streaming attempt. The same arm was retried with a fresh cluster and identical configuration. Its successful retry is included in the table.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../streamed-ray-e54cf27 --after ../streamed-ray-80a9f60 \
  --input ./contamination-run/input.parquet --output ./digest-reuse-short \
  --object-store-mib 256 --pairs 3
```

| Ray full session, 35,189 short rows | Median wall time | Input rows/s | Median MinHash stage | Max sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| Initial streaming, `e54cf27` | 11.450 s | 3,073 | 4.703 s | 2,996.9 MiB |
| Streaming with digest reuse, `80a9f60` | 11.790 s | 2,985 | 4.720 s | 2,947.5 MiB |

The short-text replay kept 33,305 rows in identical order in every run. Median whole-session time rose 3.0%, and median MinHash time rose 0.4% in these three pairs. The long-document workload benefits from digest reuse, and the short-text replay provides the measured trade-off for this machine and sample.

The combined #1291, #1292 and #1293 review branches passed 36 selected tests on a local Ray cluster. One full session per revision checked the combined branches before and after the follow-up against the independent two-row export. Both exports matched byte for byte.

[Per-run timings, sampled RSS peaks, revisions, and output digests](results-ray-shingle-digest-reuse.json)

## Measure object spilling across all three Ray changes

Reuse the 1,159 long records and seeded 32 KiB attachments from the earlier combined replay. Limit the Ray object store to 96 MiB and run the same HTML cleaning transform in every arm. Each arm uses four CPUs and two union-find actors. Rotate main, the combined #1291 and #1292 revision, and the combined #1291, #1292 and #1293 revision through all three launch positions.

The optional `--spill-stats` flag uses Ray's object-store RPC after JSONL export and before shutdown. It requires `grpcio` in the Ray worker environment. The report records cumulative bytes and object counts for spills and restores. Full session time includes the RPC and its duration is recorded separately.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --variant joint ../minhash-combined-08d3e34 \
  --after ../minhash-combined-dee3bc1 \
  --input ./long-with-attachments.parquet --expected-export ./expected-retained.jsonl \
  --output ./combined-ray-spill --object-store-mib 96 --clean-html --spill-stats --pairs 3
```

| Revision | Median full session | Input rows/s | Median MinHash | Median filter consumption | Median spilled / restored | Max sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main, `0bb1066` | 19.449 s | 59.6 | 10.594 s | 2.485 s | 2.076 / 1.617 GiB | 4,733.2 MiB |
| #1291 and #1292, `08d3e34` | 16.918 s | 68.5 | 9.674 s | 0.597 s | 1.312 / 1.310 GiB | 4,641.9 MiB |
| All three, `dee3bc1` | 20.464 s | 56.6 | 13.320 s | 0.436 s | 1.314 / 1.310 GiB | 4,629.8 MiB |

This replay used the GCS address returned by the fresh local Ray cluster. The probe took 5–38 ms per run. The first two changes improved throughput by 15.0% and spilled 36.8% fewer bytes than main. Adding #1293 preserved the spill improvement, while the median MinHash phase rose from 9.674 s to 13.320 s. The three-PR revision ran at 5.0% lower end-to-end throughput than main in this replay.

An earlier three-round replay used Ray address discovery. Its median full times were 21.102 s on main, 21.063 s with the first two changes, and 19.105 s with all three. Subtracting the probe time from each run gave medians of 19.178 s, 19.277 s and 17.142 s, respectively. Spilled bytes fell by 37.9% with all three changes. Throughput differed between campaigns, and both reproduced the lower spill volume. All 18 exports matched the independently generated 1,101-row file byte for byte, including attachments and order. Two earlier preflight attempts stopped on missing optional dependencies.

[Per-run timing, spill and restore counters, and expected export digest](results-ray-minhash-combined-spill.json)

## Separate CPU hashing from Ray task submission

Use the same 1,159-row input, with texts of 1,665–19,545 characters before HTML wrapping. At a character window of 10, every input fits within one shingle group. Compare `08d3e34` (#1291 plus #1292) with `dee3bc1` (all three changes). This isolates the effect of adding #1293 to the first two patches.

```bash
python benchmarks/document_minhash/benchmark_ray_cpu_batches.py \
  --before ../minhash-combined-08d3e34 --after ../minhash-combined-dee3bc1 \
  --input ./long-with-attachments.parquet --output ./standalone-cpu-batches \
  --workers 1 4 --pairs 3
```

The standalone benchmark runs the production `calc_minhash` entry point and captures the outgoing band messages in process. Wall span starts at the first worker's hash call and ends at the last worker's return. Each corresponding worker shard produced the same UID, destination and band digest for both checkouts in all three pairs.

| Standalone workload | #1291 and #1292 | All three changes |
| --- | ---: | ---: |
| One process, median hash span | 8.002 s | 8.077 s |
| Four processes, median hash span | 3.256 s | 3.211 s |

Separately, we timed the shingle set, SHA-1 and permutation reduction on all 4,360,256 within-document unique windows. At 4 MiB tiles, the median shingling time was 0.715 s with a direct set and 0.817 s with streamed shingling. Median permutation time was 3.368 s with 4 MiB tiles and 3.322 s with 8 MiB tiles when both used streamed shingling. The SHA-1 cache trials took 4.49–4.55 s versus 3.69 s for the existing generator. On an additional 35,189-short-row diagnostic, grouping permutation reductions across documents took 2.92–3.75 s versus 2.33 s for per-document reduction. Signatures matched within each comparison.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../minhash-combined-08d3e34 --after ../minhash-combined-dee3bc1 \
  --input ./long-with-attachments.parquet --expected-export ./expected-retained.jsonl \
  --output ./profiled-ray --object-store-mib 96 --clean-html --spill-stats \
  --profile-cpu-batches --pairs 3
```

| Ray metrics with default reader splitting | #1291 and #1292 | All three changes |
| --- | ---: | ---: |
| Median full session | 16.396 s | 20.938 s |
| Median MinHash stage | 9.443 s | 13.777 s |
| Median summed `calc_minhash` worker CPU time | 9.438 s | 10.625 s |
| Median summed HTML-cleaning worker CPU time | 0.953 s | 1.063 s |
| Median first-to-last fused-map task submission span | 6.510 s | 10.919 s |
| Median last submission to completion | 0.355 s | 0.399 s |

Ray reported 63 fused-map tasks and zero failed tasks in each session. Each profiled stage processed exactly 1,159 rows. The workload shows a wider task-submission span with #1293. Summed worker CPU time can overlap across workers, and this comparison does not identify which Ray backpressure policy limited task submission. One debug trace omitted an intermediate submission event. The first and last events and the final Ray task counts were present.

Repeat the profiled command with `--read-blocks 16` and a new output directory. All other settings and the prepared Parquet digest are identical. This passes `override_num_blocks=16` to the Ray Parquet reader. Data-Juicer already forwards the equivalent top-level `override_num_blocks` configuration from its loader. [Data-Juicer reader configuration](https://github.com/datajuicer/data-juicer/blob/0bb106602bd621e4f84f280580a5a494ca407bc6/data_juicer/config/config_all.yaml#L84-L88)

| Ray metrics with 16 reader blocks | #1291 and #1292 | All three changes |
| --- | ---: | ---: |
| Median full session | 19.260 s | 18.580 s |
| Median MinHash stage | 12.045 s | 10.107 s |
| Median first-to-last fused-map task submission span | 7.595 s | 6.269 s |
| Median spilled bytes | 409.40 MiB | 409.40 MiB |

Ray reported 16 fused-map tasks and zero failed tasks in each replay. With all three changes, the median full-session throughput was 12.7% higher at 16 blocks than with default splitting and the median spilled bytes were 68.5% lower. The first-two-PR revision ran longer at 16 blocks than with default splitting. These are three-pair results on one fixture with a deliberately small object store. All 12 profiled exports matched the same independent 1,101-row file byte for byte.

[Per-run checksums, phase totals and Ray scheduler metrics](results-ray-minhash-single-group-cpu.json)

## Keep the single-group character shingle path bounded

The candidate in `d9df608` builds a set directly when a character-tokenized document fits in one 131,072-window group. ASCII input is encoded once and sliced by byte offset. Non-ASCII input still slices by Unicode code point before encoding. This character-tokenization path uses the previous 8 MiB permutation tile. Longer character documents use the 4 MiB tile and exact digest table. The integration checkout `8d2061d` includes #1291 and #1292.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../minhash-combined-08d3e34 --variant streamed ../minhash-combined-dee3bc1 \
  --after ../minhash-combined-8d2061d \
  --input ./long-with-attachments.parquet --expected-export ./expected-retained.jsonl \
  --output ./single-group-wide --object-store-mib 96 --clean-html --spill-stats \
  --profile-cpu-batches --pairs 3
```

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../minhash-combined-dee3bc1 --after ../minhash-combined-8d2061d \
  --input ./very-long.parquet --expected-export ./very-long-expected.jsonl \
  --output ./single-group-very-long --object-store-mib 256 --pairs 3
```

| Wide Ray fixture | Median full session | Input rows/s | Median MinHash | Maximum sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| #1291 and #1292, `08d3e34` | 17.241 s | 67.22 | 9.657 s | 4,624.2 MiB |
| All three before single-group handling, `dee3bc1` | 18.421 s | 62.92 | 11.083 s | 4,628.0 MiB |
| All three with single-group handling, `8d2061d` | 16.998 s | 68.19 | 9.657 s | 4,685.6 MiB |

With default reader splitting, the single-group revision was faster than the earlier three-PR revision in all three rounds, with an 8.4% increase in median session throughput. The nine exports matched the independent 1,101-row oracle byte for byte.

| Very-long Ray fixture | Median full session | Median sampled process-tree RSS peak | Maximum sampled process-tree RSS |
| --- | ---: | ---: | ---: |
| Earlier integration, `dee3bc1` | 14.787 s | 2,611.0 MiB | 2,612.4 MiB |
| Single-group integration, `8d2061d` | 14.737 s | 2,612.2 MiB | 2,690.7 MiB |

The six very-long sessions matched the independent two-row export. The single-group checkout had a higher sampled maximum across the full process tree in one session. The median sampled peak differed by 1.2 MiB.

Use the earlier 35,189-row contamination input for the short-text full-session replay and the two isolated 2,097,152-character profiles. The isolated profile captures the complete band messages, UID and actor destination produced by the standalone PR revisions.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../minhash-combined-dee3bc1 --after ../minhash-combined-8d2061d \
  --input ./contamination-run/input.parquet --output ./single-group-short \
  --object-store-mib 256 --pairs 3

python benchmarks/document_minhash/benchmark_ray_shingles.py \
  --before ../streamed-ray-80a9f60 --after ../streamed-ray-d9df608 \
  --input ./contamination-run/input.parquet --output ./single-group-worker \
  --sizes 2097152 --pairs 3
```

The short-text full-session median was 12.109 s before and 12.052 s with single-group handling. The MinHash stage medians were 5.090 s and 4.961 s. All six completed sessions kept the same 33,305 rows in the same order. One initial session on the earlier revision stopped when the Windows Ray runtime agent could not bind its local port. That session was retried with identical settings.

| Isolated 2,097,152-character input | Median hash time, before and after | Median peak working set, before and after |
| --- | ---: | ---: |
| Mixed text | 3.354 and 3.327 s | 279.16 and 279.23 MiB |
| Repeated text | 0.258 and 0.249 s | 238.11 and 238.52 MiB |

All isolated runs matched the original actor band bytes, UID and destination.

Repeat the isolated command with `--sizes 131081 131082` and a new output directory to exercise the two sides of the threshold with the same 10-character window.

| Isolated mixed input | Character windows | Median peak working set, before and after |
| --- | ---: | ---: |
| 131,081 characters | 131,072 | 228.70 and 238.84 MiB |
| 131,082 characters | 131,073 | 228.82 and 228.51 MiB |

At the highest window count that uses the direct set and larger tile, median working set rose by 10.14 MiB. The fixture with one additional window uses streaming. Its working set stayed within 0.31 MiB of the earlier revision. All boundary signatures and actor destinations matched.

The standalone patch passed 11 focused tests. The combined checkout passed 37 selected tests, with three deselected. [Per-session timings, signatures, sampled peaks and retry details](results-ray-minhash-single-window-fast-path.json)

## Compare tile limits on a mixed-length Ray fixture

[Replay bounded shingles against upstream main](ray-minhash-bounded-shingles-current-main.md) compares the integrated #1293 revision in complete Ray sessions on this fixture.

The fixture retains the 1,159 rows and attachments from the wide replay and interleaves 203 seeded rows. There are 128 short texts, 64 texts one window apart at the cutoff, eight 262,144-character texts and three 2,097,152-character rows, including one exact copy with a different attachment. Seeded texts include both ASCII and Chinese characters. The independent expected export keeps the first occurrence of each text in row order and retains its original attachment.

```bash
python benchmarks/document_minhash/make_mixed_shingle_fixture.py \
  --input ./long-with-attachments.parquet --expected-export ./expected-retained.jsonl \
  --output ./mixed-shingle-fixture

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../minhash-combined-dee3bc1 --variant current ../minhash-combined-8d2061d \
  --after ../minhash-combined-e5a2d63 \
  --input ./mixed-shingle-fixture/mixed-with-attachments.parquet \
  --expected-export ./mixed-shingle-fixture/mixed-expected.jsonl \
  --output ./mixed-shingle-ray --object-store-mib 128 --clean-html --spill-stats --pairs 3
```

The three revisions use the same two union-find actors, four-CPU local Ray cluster, Parquet input, HTML cleaning and default reader splitting. The candidate keeps the direct character shingle set for a single group and uses the 4 MiB permutation tile limit across both paths.

| Mixed Ray fixture | Median full session | Input rows/s | Median MinHash stage | Median sampled process-tree RSS peak |
| --- | ---: | ---: | ---: | ---: |
| Streaming integration before the single-group path, `dee3bc1` | 46.146 s | 29.51 | 38.654 s | 5,069.1 MiB |
| Single-group integration with 8 MiB for that path, `8d2061d` | 44.149 s | 30.85 | 36.608 s | 5,090.3 MiB |
| Single-group integration with a uniform 4 MiB tile, `e5a2d63` | 47.070 s | 28.94 | 38.891 s | 5,019.0 MiB |

All nine sessions reproduced the complete 1,303-row expected export, including attachments and order. Median spill volume was about 2.58 GiB for each revision. The current PR's integration gained 4.5% throughput over the earlier streaming implementation. The uniform-tile candidate lowered median sampled process-tree RSS by 71 MiB but had 6.2% lower throughput than the current PR's integration, running slower in every round.

```bash
python benchmarks/document_minhash/benchmark_ray_shingles.py \
  --before ../streamed-ray-d9df608 --after ../streamed-ray-ec29928 \
  --input ./contamination-run/input.parquet --output ./mixed-shingle-cutoff \
  --sizes 131081 131082 --pairs 3
```

| Isolated mixed input | Character windows | Median peak working set, current PR and uniform tile |
| --- | ---: | ---: |
| 131,081 characters | 131,072 | 238.79 and 228.69 MiB |
| 131,082 characters | 131,073 | 228.61 and 229.14 MiB |

Every isolated replay matched the same band messages, destination and UID as the preceding cutoff benchmark. The 4 MiB tile saved 10.10 MiB at the direct-path boundary. The PR keeps the 8 MiB single-group tile given the throughput difference on this mixed fixture. The uniform candidate passed 11 focused tests and 37 selected integration tests, with three integration tests deselected. [Per-run throughput, spill counters, working sets and checksums](results-ray-minhash-mixed-shingle-lengths.json)

## Send contiguous UIDs as ranges during Ray MinHash filtering

The patch checks for consecutive integer UIDs across Arrow chunks. It sends each union-find actor the start UID, row offset and length of a range within its partition. The actor looks up the same UIDs in its duplicate set and returns the dropped row indices. The existing per-row query route handles shuffled or gapped inputs. Both signed and unsigned UIDs retain Python integer semantics at the partition boundaries.

```bash
python benchmarks/document_minhash/benchmark_ray_uid_filter.py \
  --before ../main-0bb1066 --after ../ray-uid-ranges-ff836c6 \
  --output ./uid-filter-actors --rows 262144 --batch-size 16384 --pairs 3 --repeats 5
```

The isolated benchmark uses four real Ray actors with a prepared duplicate set. It times the production filter, including Ray requests and responses, after actors and inputs are ready. It checks the exact retained row positions and values on every iteration.

```bash
python benchmarks/document_minhash/make_repeated_uid_fixture.py \
  --input ./contamination-run/input.parquet --output ./uid-repeated.parquet --copies 2

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../ray-uid-ranges-ff836c6 \
  --input ./uid-repeated.parquet --expected-export ./short-text-retained.jsonl \
  --output ./uid-filter-complete --object-store-mib 256 --read-blocks 16 --profile-cpu-batches --pairs 3
```

The full-pipeline fixture keeps the original 35,189 query rows at the beginning of the input and appends two exact text copies with separate external IDs. The 33,305-row export from the original short-text fixture is the oracle for the resulting 105,567-row input. This verifies that the original rows are retained in order after the copies are added.

| Measurement | Main | UID ranges |
| --- | ---: | ---: |
| Prepared actors, consecutive UID median | 0.465 s | 0.033 s |
| Prepared actors, shuffled UID median | 0.461 s | 0.500 s |
| Full Ray session, wall-time median | 19.409 s | 19.712 s |
| Full Ray session, time to consume the filtered result | 0.408 s | 0.341 s |
| Full Ray session, summed filter worker CPU-time median | 0.313 s | 0.063 s |

Each session used a fresh local Ray instance. The isolated test alternates UID layouts within each process. All three consecutive pairs got faster. The shuffled comparisons were within 0.5% in two pairs and about 26% slower in one pair. The full-session results show a 16.5% reduction in filter consumption time and a 1.6% increase in total median wall time. The six complete exports matched the same 33,305-row oracle byte for byte.

The patch also reproduced that export on an integration checkout containing #1291, #1292 and #1293. The standalone and integrated checkouts passed 31 and 39 selected tests, respectively, with three deselected in each run. [Per-run timings, paired differences, and retained-row checksums](results-ray-minhash-contiguous-uid-ranges.json)

## Reduce BTS union-find merge overhead

The standalone patch `b18c81a` uses the roots compressed during the first rebalancing pass to select each partition's representative. During edge exchange it retains the original parent dictionary for convergence and builds the next dictionary with locally owned keys. A single actor copies the dictionary directly and skips partition routing.

Use the same 105,567-row repeated Parquet and 33,305-row expected export from the contiguous UID benchmark above. Each session includes local Ray startup, Parquet reading, MinHash, union-find merge, filtering, JSONL export, and shutdown. The four-CPU Ray cluster and the four union-find actors are held constant. The runs alternate which revision starts each pair.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../bts-merge-b18c81a \
  --input ./uid-repeated.parquet --expected-export ./short-text-retained.jsonl \
  --output ./bts-merge-complete --object-store-mib 256 --read-blocks 16 \
  --union-find-actors 4 --pairs 3
```

| Full Ray session, three runs per revision | Main | Merge patch |
| --- | ---: | ---: |
| Median union-find merge | 1.352 s | 1.194 s |
| Median wall time | 19.944 s | 19.690 s |
| Input throughput from median wall time | 5,293 rows/s | 5,361 rows/s |
| Maximum sampled process-tree RSS | 3,993.0 MiB | 4,025.4 MiB |

Merge time fell 11.6% and session throughput rose 1.3% on this fixture. The candidate was faster in every pair. Peak memory for the full process tree was 32.3 MiB higher at the maximum across runs. The six complete exports matched the 33,305-row oracle byte for byte.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_merge.py \
  --before ../main-0bb1066 --after ../bts-merge-b18c81a \
  --output ./bts-merge-phases --rows 400000 --pairs 3
```

The isolated benchmark times production merge methods on deterministic graphs. It captures edge-buffer writes locally and measures a fresh process for each run. The maximum working set is read after the timed phase and before checking the ordered parent maps and outgoing edges. Their checksums match across every pair.

| Isolated case | Median time, before and after | Median peak working set, before and after |
| --- | ---: | ---: |
| Edge exchange, four partitions | 92.2 and 61.6 ms | 224.45 and 209.46 MiB |
| Edge exchange, one partition | 42.2 and 31.0 ms | 219.41 and 219.44 MiB |
| Rebalance chained parents | 302.3 and 257.0 ms | 228.59 and 228.20 MiB |

The four-partition edge fixture has 400,000 parent entries, of which 100,000 belong to the actor. Actual retention varies with the distribution of document UIDs and duplicates. The full-session results cover one local CPU cluster on Windows.

The same full command with `--pairs 1` compared the integration revisions `f45afdd` and `0579f6d` containing #1291 through #1294. Both exported the exact oracle and merge time fell from 1.582 to 1.199 seconds. The standalone and combined checkouts passed 31 and 41 selected tests respectively. Each run deselected the two C++ deduplication tests and the tag selection. [Per-run timings, working sets and checksums](results-ray-minhash-bts-merge.json)

### Exchange memory across partition loads

The four-partition probe uses 100,000, 400,000 and 1,600,000 parent entries with 25%, 90% or 100% retained by the measured actor. It places the local keys first and distributes the remaining keys among the other three partitions. The grid includes a fully local workload in a four-actor configuration. Each cell uses three alternating pairs in fresh processes. The outgoing buffers are captured locally without Ray transport. All paired checksums cover the ordered outgoing edges, the next parent map and the full previous graph.

```bash
for rows in 100000 400000 1600000; do
  for owned in 25 90 100; do
    python benchmarks/document_minhash/benchmark_ray_bts_merge.py \
      --before ../main-0bb1066 --after ../bts-merge-b18c81a \
      --output "./bts-exchange-${rows}-${owned}" --rows "$rows" --owned-percent "$owned" --pairs 3
  done
done
```

| Parent entries | Local entries | Median exchange time, before and after | Median incremental peak working set, before and after |
| ---: | ---: | ---: | ---: |
| 100,000 | 25% | 23.6 and 16.0 ms | 5.9 and 2.6 MiB |
| 400,000 | 25% | 96.6 and 64.4 ms | 27.4 and 10.2 MiB |
| 1,600,000 | 25% | 383.4 and 267.4 ms | 109.6 and 40.4 MiB |
| 100,000 | 90% | 13.0 and 15.2 ms | 5.1 and 8.6 MiB |
| 400,000 | 90% | 56.0 and 74.2 ms | 22.9 and 31.9 MiB |
| 1,600,000 | 90% | 228.4 and 260.9 ms | 91.1 and 127.2 MiB |
| 100,000 | 100% | 11.0 and 15.2 ms | 5.0 and 8.6 MiB |
| 400,000 | 100% | 48.0 and 70.9 ms | 22.1 and 31.8 MiB |
| 1,600,000 | 100% | 180.1 and 245.5 ms | 88.2 and 127.1 MiB |

Incremental peak is the median of the per-run process peak minus the working set before exchange. With 25% local entries the increase above the starting working set at 1.6 million entries fell by 69.2 MiB. At 90% or 100% local entries, inserting most keys individually into a new dictionary was more expensive than the original dictionary copy on this machine. These synthetic graphs measure the effect of ownership skew. Its prevalence in production jobs is unknown.

For the full-session control with fewer duplicate rows, pass the original 35,189-row `./contamination-run/input.parquet` to the full command. Use the original input preparation linked in the CPU MinHash section and a fresh output directory. All six runs reproduced the same expected 33,305 rows in order. Merge time changed from 221 to 206 ms. Overall throughput changed from 2,925 to 2,915 rows/s and the maximum sampled process-tree RSS changed from 3,741 to 3,768 MiB. [Scale matrix, lower-duplicate runs and checksums](results-ray-minhash-bts-merge-skew.json)

### Select the parent map strategy from observed ownership

Revision `fbb99c3` records foreign keys in insertion order during edge collection. When at most half the keys leave the partition, it copies the original map and deletes those keys from the copy. When most keys leave, it walks the ordered list of foreign keys and builds the smaller local map. The original complete map remains available for convergence and the next round.

Repeat the commands above with `--after ../bts-merge-fbb99c3`. Run the 400,000-entry case at 25%, 50%, 75%, 90% and 100% local ownership. Run the 1,600,000-entry case at 25%, 90% and 100%. The 50% case exercises the equality boundary of the copy path. The same fields and checksums are captured for each run.

| Parent entries | Local entries | Median exchange time, main and adaptive | Median incremental peak working set, main and adaptive |
| ---: | ---: | ---: | ---: |
| 400,000 | 25% | 96.5 and 78.3 ms | 27.5 and 15.5 MiB |
| 400,000 | 50% | 81.5 and 66.2 ms | 25.7 and 25.7 MiB |
| 400,000 | 75% | 67.9 and 59.5 ms | 23.9 and 23.2 MiB |
| 400,000 | 90% | 56.1 and 52.6 ms | 22.8 and 22.5 MiB |
| 400,000 | 100% | 48.8 and 47.0 ms | 22.1 and 22.1 MiB |
| 1,600,000 | 25% | 384.8 and 328.5 ms | 109.6 and 60.1 MiB |
| 1,600,000 | 90% | 217.0 and 206.6 ms | 91.1 and 91.1 MiB |
| 1,600,000 | 100% | 179.9 and 177.0 ms | 88.2 and 88.2 MiB |

The adaptive implementation saves less memory on the 25%-local graph than the first patch. It retains a list of foreign keys in the exchange. At 1.6 million entries and 90% or 100% local keys, the exchange no longer showed the time and memory increases measured on the first patch.

| CPU Ray workload | Wall time, before and after | Merge time, before and after | Input throughput, before and after | Maximum sampled process-tree RSS, before and after |
| --- | ---: | ---: | ---: | ---: |
| 105,567 rows with repeated copies, three pairs | 19.937 and 19.746 s | 1.354 and 1.220 s | 5,295 and 5,346 rows/s | 3,991.3 and 4,034.0 MiB |
| 35,189 original rows, first three pairs | 12.125 and 12.737 s | 0.212 and 0.246 s | 2,902 and 2,763 rows/s | 3,770.7 and 3,762.8 MiB |
| 35,189 original rows, additional three pairs | 12.236 and 12.330 s | 0.221 and 0.222 s | 2,876 and 2,854 rows/s | 3,769.2 and 3,747.2 MiB |
| 35,189 original rows, all six pairs | 12.152 and 12.484 s | 0.214 and 0.234 s | 2,896 and 2,819 rows/s | 3,770.7 and 3,762.8 MiB |
| 105,567 rows, prior changes combined, one pair | 19.292 and 20.206 s | 1.304 and 1.197 s | 5,472 and 5,225 rows/s | 3,969.6 and 3,958.2 MiB |

The three high-duplicate pairs each ran faster end to end. Across the six lower-duplicate pairs, overall throughput fell 2.7%. The one-pair integration test compares `f45afdd` with `ef0e386` and checks compatibility with #1291 through #1294. All 20 sessions reproduced the expected 33,305-row export in order. The standalone and integration checkouts passed 31 and 41 selected tests respectively, with three deselected in each run. [All adaptive measurements, revisions and checksums](results-ray-minhash-bts-merge-adaptive.json)

### Attribute the lower-duplicate session timings

Use the same 35,189 original rows and the same four-actor cluster limits. The optional profiler times Ray startup, setup, the operator call, filtered result consumption, JSONL export and shutdown. Inside the production merge loop, it measures driver wait time at the redistribution, balancing, exchange and final squeeze barriers. These barrier durations include Ray scheduling and inter-process waits. They measure time after actor calls are submitted. The operator's existing total merge timer also covers submission and profiler logging.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../bts-merge-fbb99c3 \
  --input ./contamination-run/input.parquet --expected-export ./short-text-retained.jsonl \
  --output ./bts-phase-ab --object-store-mib 256 --read-blocks 16 \
  --union-find-actors 4 --profile-session --pairs 6
```

Run the same command with both revisions set to `../main-0bb1066`, `--output ./bts-phase-aa` and `--pairs 4` for the same-revision control. The two comparisons alternate which arm runs first and start a fresh cluster for each arm. The A/A range estimates local variation over four pairs.

| Stage | A/B medians, main and patch | A/B paired difference range | A/A paired difference range |
| --- | ---: | ---: | ---: |
| Full session | 12.300 and 12.247 s | −458 to +336 ms | −453 to +55 ms |
| MinHash stage | 4,792 and 4,715 ms | −244 to +182 ms | −314 to +163 ms |
| Ray shutdown | 632 and 578 ms | −325 to +202 ms | −213 to −13 ms |
| Entire merge | 219 and 221 ms | −50 to +87 ms | −2 to +46 ms |
| Exchange barriers, summed per session | 9.6 and 10.2 ms | −37 to +53 ms | −0.5 to +21 ms |

The paired differences are after minus before within each pair. The profiled A/B timing was near flat, following a 2.7% throughput drop in the earlier unprofiled A/B run. The same-revision comparison showed hundreds of milliseconds of full-session variation, including in MinHash and shutdown. This study leaves the cause of the earlier drop unresolved. All sessions used four exchange rounds and wrote exactly the same 33,305 expected rows. [Individual session timings, paired differences and digests](results-ray-minhash-bts-attribution.json)

### Sort buffered band pairs as contiguous columns

The column-sort revision `682088f` copies each pending packed block into contiguous key and UID columns and releases the original block. NumPy returns the row order with the key first and UID as the tie breaker. The actor reads the ordered keys in bounded chunks across run boundaries and gathers UIDs for repeated-key runs. The underlying union operations still receive the same sequence of UIDs.

Replay the initial redistribution barrier on the same 35,189 original rows and 105,567 rows with repeated copies, using the full-session command above with `--after ../bts-flush-682088f`, `--profile-session` and `--pairs 4`. Use a fresh output directory for each input. The separate integration command compares `ef0e386` with `17a8051` on the repeated workload with one pair and the same flags.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_flush.py \
  --before ../main-0bb1066 --after ../bts-flush-682088f \
  --output ./bts-flush-1m --rows 1048576 --width 36 --duplicate-percent 50 --pairs 3
```

The isolated command feeds deterministic packed blocks into the real actor flush method. It measures consolidation, sorting, boundary scans and union of equal-key groups. Each run uses a fresh process and hashes the ordered parent map after timing. The increment in working set is the process peak minus the working set immediately before flush.

| Buffered pairs | Key width | Extra repeated pairs | Median flush time, main and column sort | Median incremental peak working set, main and column sort |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 36 bytes | 0% | 31.4 and 7.7 ms | 2.76 and 2.30 MiB |
| 262,144 | 36 bytes | 0% | 136.5 and 37.2 ms | 8.00 and 13.62 MiB |
| 262,144 | 36 bytes | 50% | 251.5 and 169.5 ms | 17.13 and 17.55 MiB |
| 1,048,576 | 36 bytes | 0% | 604.2 and 205.6 ms | 25.05 and 23.19 MiB |
| 1,048,576 | 36 bytes | 50% | 1,081.5 and 794.6 ms | 68.86 and 64.05 MiB |
| 262,144 | 20 bytes | 50% | 242.7 and 163.4 ms | 18.37 and 20.38 MiB |

| Full Ray workload | Median initial redistribution | Median merge | Input throughput | Maximum sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 35,189 original rows, four pairs | 158 and 105 ms | 200 and 167 ms | 2,836 and 2,850 rows/s | 3,740.1 and 3,766.2 MiB |
| 105,567 repeated rows, four pairs | 648 and 595 ms | 1,329 and 1,274 ms | 5,299 and 5,303 rows/s | 3,988.4 and 4,031.7 MiB |
| 105,567 rows on the integration branch, one pair | 633 and 545 ms | 1,244 and 1,170 ms | 5,340 and 5,507 rows/s | 3,962.5 and 3,968.0 MiB |

Both standalone workloads had near-flat end-to-end throughput and higher maximum sampled process-tree RSS. The integration result is a one-pair compatibility check with #1291 through #1295. All 18 sessions reproduced the expected 33,305 rows in order. The standalone and integration branches passed 30 and 42 selected tests respectively, with three deselected in each. The shared image operator's UID regression also passed. [Individual runs, parent-map checksums and exact output digests](results-ray-minhash-bts-column-sort.json)

#### Limit the sorted-key scan workspace

Revision `6b13f6d` uses a 2 MiB target for the gathered keys while scanning sorted indices. The scan includes the previous key when checking a chunk boundary. The smaller key slice also reduces the temporary boundary index arrays. The key and UID columns and the global lexicographic order retain their original sizes.

Re-run the isolated command with `--before ../bts-flush-682088f --after ../bts-scan-6b13f6d`. Use the same six combinations of entry counts, key widths and duplicate rates in the preceding table. The full-session replay uses `--before ../main-0bb1066 --variant previous ../bts-flush-682088f --after ../bts-scan-6b13f6d --profile-session --pairs 3` on each of the two Parquet inputs with the previous four-actor configuration. Each round rotates the three revisions through the run order. The integration replay compares `17a8051` with `6132aee` on the repeated input in one pair.

| Buffered pairs | Width | Extra repeated pairs | Median flush time, 8 MiB and 2 MiB scans | Median incremental peak working set, 8 MiB and 2 MiB scans |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 36 bytes | 0% | 7.4 and 7.3 ms | 2.30 and 2.25 MiB |
| 262,144 | 36 bytes | 0% | 38.3 and 35.7 ms | 13.62 and 8.00 MiB |
| 262,144 | 36 bytes | 50% | 165.9 and 172.5 ms | 17.56 and 15.30 MiB |
| 1,048,576 | 36 bytes | 0% | 205.0 and 200.7 ms | 23.19 and 12.05 MiB |
| 1,048,576 | 36 bytes | 50% | 803.8 and 792.9 ms | 64.05 and 61.49 MiB |
| 262,144 | 20 bytes | 50% | 156.7 and 169.0 ms | 20.38 and 17.98 MiB |

The smaller scan used less peak working set in all six isolated comparisons. The 20-byte repeated workload had the largest time cost of the change, 12.3 ms. All 36 isolated runs matched the original ordered parent-map digest for their fixture.

| Workload | Revision | Median initial redistribution | Median wall time | Maximum sampled process-tree RSS |
| --- | --- | ---: | ---: | ---: |
| 35,189 original rows | Main | 156 ms | 12.054 s | 3,793.7 MiB |
| 35,189 original rows | 8 MiB scan | 101 ms | 12.187 s | 3,765.9 MiB |
| 35,189 original rows | 2 MiB scan | 104 ms | 12.114 s | 3,765.5 MiB |
| 105,567 repeated rows | Main | 634 ms | 19.635 s | 3,992.0 MiB |
| 105,567 repeated rows | 8 MiB scan | 576 ms | 19.829 s | 3,989.2 MiB |
| 105,567 repeated rows | 2 MiB scan | 593 ms | 20.047 s | 3,986.3 MiB |

The 2 MiB revision retained its initial redistribution improvement relative to main. End-to-end throughput in this replay was 0.5% lower on the original rows and 2.1% lower on the repeated rows. The one-pair integration replay took 19.852 and 19.811 seconds, with initial redistribution taking 547 and 604 ms. All 20 sessions matched the same 33,305-row export byte for byte. The standalone and integration checkouts passed 30 and 42 selected tests, respectively. The image UID regression passed on the standalone checkout. [Per-run timings, peaks and checksums](results-ray-minhash-bts-column-scan.json)

### Replay mixed UID layouts on two Ray nodes

The synthetic fixtures contain 12,288 rows and 4,096 duplicate groups each. Each layout has forward-consecutive, reverse-ordered and shuffled sparse UID spans. The signed layout includes the minimum and maximum int64 values. The unsigned layout crosses the signed 64-bit boundary and reaches the maximum uint64 value. The fixture generator writes an independent oracle by taking the row with the minimum UID in each group and preserving input order. With four union-find partitions, 3,480 signed groups and all 4,096 unsigned groups span partitions.

```bash
python benchmarks/document_minhash/make_ray_bts_uid_fixture.py --output ./ray-uid-fixture

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../bts-stack-6132aee \
  --input ./ray-uid-fixture/signed.parquet --expected-export ./ray-uid-fixture/signed.expected.jsonl \
  --output ./bts-signed-two-nodes --object-store-mib 256 --read-blocks 16 \
  --union-find-actors 4 --local-nodes 2 --prepared-uids --profile-session --pairs 2
```

Repeat with the unsigned input and oracle and a new output directory. For the single-node checks, use `--local-nodes 1 --pairs 1`. The two-node runs start two raylets on loopback, each with two CPU slots and half the total object-store allocation. The benchmark queries the live node placement of the union-find and edge-buffer actors after export and requires both roles to span both nodes. The recorded host runs Windows and Ray 2.52.0. Ray lists Windows multi-node execution as experimental. [Ray mini-cluster testing guidance](https://docs.ray.io/en/latest/ray-contribute/testing-tips.html)

To replay input reuse under object-store pressure, set `--attachment-bytes 16384` when generating the fixtures in a new directory. Use the wide signed fixture, add `--variant reuse ../reuse-a650518 --spill-stats` and change to `--object-store-mib 192 --pairs 3`. Keep the remaining two-node arguments and use a new output directory. Each wide input carries 192 MiB of decoded ASCII attachments before Arrow metadata. The driver reads Ray's spill and restore counters after writing the JSONL export.

| UID fixture | Ray nodes | Completed runs | Median wall time, main and stack |
| --- | ---: | ---: | ---: |
| Signed | 1 | 2 | 10.832 and 10.336 s |
| Unsigned | 1 | 2 | 10.368 and 10.393 s |
| Signed | 2 | 4 | 11.218 and 11.170 s |
| Unsigned | 2 | 4 | 11.726 and 11.518 s |

All 12 timed runs matched the 4,096-row fixture oracle byte for byte. One initial unsigned stack trial stalled at Parquet sampling after a Ray worker registration failure. The replay reused the completed baseline observation and ran the missing trials. The timed two-node sessions all placed two union-find and two edge-buffer actors on each raylet.

| 192 MiB wide signed replay, three runs per revision | Median full wall time | Median filter consumption | Median spilled | Median restored | Maximum sampled process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main | 16.653 s | 1.994 s | 517.2 MiB | 177.8 MiB | 5,770.3 MiB |
| Input reuse alone, `a650518` | 16.232 s | 1.402 s | 371.8 MiB | 202.0 MiB | 5,389.8 MiB |
| Combined stack, `6132aee` | 17.204 s | 1.674 s | 371.7 MiB | 234.3 MiB | 5,405.6 MiB |

The isolated input-reuse patch reduced median spilled bytes by 28.1% and increased median end-to-end throughput by 2.6% in this replay. The combined stack also reduced spill volume and used 3.3% more wall time than main. The restore counter was higher on both patched revisions. All nine wide runs matched the oracle, including the full attachment and row order. [Per-run measurements, live actor placement and output checksums](results-ray-minhash-bts-two-node-uids.json)

#### Attribute runtime across the wide-row stack

Run the wide signed replay with the same Parquet and expected export, four CPU slots, four union-find actors and a total 192 MiB object store shared between two local Ray nodes. All four revisions reuse the materialized input. The next revision adds CPU MinHash workspace and shingle changes, the third adds consecutive UID range queries, and the last adds the union-find and band-sort improvements.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../reuse-a650518 --variant cpu ../bts-cpu-8d2061d \
  --variant ranges ../bts-ranges-f45afdd --after ../bts-stack-6132aee \
  --input ./ray-wide-uid-fixture/signed.parquet \
  --expected-export ./ray-wide-uid-fixture/signed.expected.jsonl \
  --output ./bts-wide-ablation --object-store-mib 192 --read-blocks 16 \
  --union-find-actors 4 --local-nodes 2 --prepared-uids --profile-session \
  --profile-cpu-batches --spill-stats --pairs 4
```

Each revision occupies each position once in the rotating order. The worker timings sum process CPU time across MinHash and filter batches. Wall times also include Ray waits, spill and restore work, process launch and shutdown. CPU batch sums and cumulative cluster spill counters measure different parts of the workload.

| Revision | Full wall time | MinHash wall time | MinHash worker CPU | Filter wall time | Merge wall time | Restored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input reuse | 16.964 s | 7.202 s | 3.438 s | 1.717 s | 184 ms | 185.9 MiB |
| Add CPU hashing changes | 16.938 s | 7.644 s | 3.320 s | 1.509 s | 161 ms | 210.1 MiB |
| Add UID ranges | 16.756 s | 7.383 s | 3.352 s | 1.581 s | 170 ms | 222.2 MiB |
| Add merge changes | 16.810 s | 7.744 s | 3.242 s | 1.470 s | 144 ms | 230.3 MiB |

Adding all three groups to input reuse changed full-session time by −0.589 to +0.453 seconds across the four rotations. The median paired difference was −0.185 seconds. The earlier series without batch CPU logging gave medians of 16.232 seconds for input reuse and 17.204 seconds for the stack. Together these runs show variable total time for the same fixture.

The stack's MinHash stage wall time increased in all four pairs relative to input reuse. The median paired increase was 0.553 seconds, with a paired decrease of 0.195 seconds in summed hashing-worker CPU time. Cluster-wide restored volume increased by 28.3 MiB at the paired median. Those counters cover the whole session, so the experiment leaves the source of the time outside hashing-worker CPU unresolved. Comparing the last two revisions, adding the merge changes reduced redistribution by 17.4 ms at the paired median and changed total wall time by −0.492 to +1.281 seconds.

All 16 sessions exported the same 4,096 expected rows with full attachments and original order. Each hashing and filtering CPU summary accounts for all 12,288 input rows. [Individual results, phase medians and paired differences](results-ray-minhash-bts-two-node-ablation.json)

## Send shuffled and gapped UID queries as columns

Ray BTS MinHash sends non-null integer UIDs and their original row offsets in two arrays per union-find partition. The actor still checks exact membership in its duplicate set. Consecutive UIDs continue to use the range path, and other input types keep the existing tuple path. The baseline is the earlier range-only revision `ff836c6` of #1294. The published column-query revision is `fa5c530`. The results preserve the locally measured commit IDs and identify the matching published Git trees.

```bash
python benchmarks/document_minhash/benchmark_ray_uid_filter.py \
  --before ../ray-uid-ranges-ff836c6 --after ../ray-uid-columns-fa5c530 \
  --output ./uid-column-actors-16k --rows 262144 --batch-size 16384 --pairs 3 --repeats 5
```

Repeat with `--batch-size 1024 --output ./uid-column-actors-1k`. Each process prepares four Ray actors and checks retained row positions and values on every measured iteration. The medians summarize three alternating pairs with five warm iterations per layout and revision.

| UID layout | Rows per filter batch | Range-only filter | Filter with column queries |
| --- | ---: | ---: | ---: |
| Shuffled | 16,384 | 586 ms | 55 ms |
| Shuffled | 1,024 | 832 ms | 452 ms |
| Consecutive | 16,384 | 38 ms | 32 ms |
| Consecutive | 1,024 | 260 ms | 293 ms |

For the full deduplication sessions, take the same 35,189 multilingual text rows from the contamination input, append two exact text copies with distinct external IDs, and assign integer UIDs with a stride of 13. The independent expected export is the earlier 33,305-row retained JSONL from the original input. The UID spacing preserves representative selection and exercises the new route. Run with four CPUs and four union-find actors on local Ray 2.52.0. Each fresh process includes input reading, MinHash, merge, filtering, JSONL export and shutdown.

```bash
python benchmarks/document_minhash/make_repeated_uid_fixture.py \
  --input ./contamination-run/input.parquet --output ./uid-gapped-repeated.parquet \
  --copies 2 --uid-stride 13

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../ray-uid-ranges-ff836c6 --after ../ray-uid-columns-fa5c530 \
  --input ./uid-gapped-repeated.parquet --expected-export ./short-text-retained.jsonl \
  --output ./uid-columns-complete --object-store-mib 256 --read-blocks 16 \
  --union-find-actors 4 --prepared-uids --profile-session --profile-cpu-batches --pairs 4
```

| Measurement across 105,567 input rows | Range-only revision | Column-query revision |
| --- | ---: | ---: |
| Median summed filter worker CPU time | 305 ms | 78 ms |
| Median time to consume the filtered result | 452 ms | 404 ms |
| Median full-session wall time | 20.022 s | 19.960 s |
| Input rows per second at median full-session time | 5,273 | 5,289 |
| Maximum sampled process-tree RSS | 4,038 MiB | 4,000 MiB |

Summed filter worker CPU time fell in all four pairs. In one session all column-query batches were below the Windows process CPU timer's resolution. Filter consumption took less time in three pairs. The full sessions were faster in two pairs and slower in two, with paired changes ranging from −0.94 to +0.57 seconds. The measured 0.3% difference in median throughput is within that run-to-run variation. All eight exports matched the independent 33,305-row file byte for byte, including row order.

The combined #1291–#1296 checkout also matched both independent signed and unsigned UID oracles on two Ray nodes on the same Windows host. Use the earlier two-node fixture command with `--before ../bts-stack-6132aee --after ../bts-stack-71eab38 --pairs 1` and a fresh output directory for each layout. Each of the four full sessions placed union-find and edge-buffer actors on both nodes and exported the expected 4,096 rows from its 12,288 input rows. The focused suites passed 32 tests on the standalone branch and 43 on the combined checkout, with three deselected in each run. The shared image operator's UID regression passed on the combined checkout. [Per-run measurements, output checksums and actor placement](results-ray-minhash-sparse-uid-columns.json)

## Send CPU MinHash band keys and UIDs as columns

The CPU worker writes the existing band key bytes into a fixed-width array and groups keys and UIDs by their original partition rule. The receiving actor reuses the existing packed key buffer and exact union logic. The worker's multiband buffer grows with nonempty documents, and each empty document contributes a single sentinel key in its original position. The baseline is main at `0bb1066` and the patch is `b3de762`.

Use the same 35,189 original multilingual query rows and the 105,567-row gapped-UID file from the preceding benchmark. Both workloads have the same independent 33,305-row JSONL oracle. Each pair alternates the order of fresh Ray sessions. The full session includes startup, input, hashing, merge, filtering, export and shutdown. The profiling code checks every recorded input row for hashing and filtering and sums process CPU time across workers.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../band-columns-b3de762 \
  --input ./uid-gapped-repeated.parquet --expected-export ./short-text-retained.jsonl \
  --output ./bts-band-columns-repeated --object-store-mib 256 --read-blocks 16 \
  --union-find-actors 4 --prepared-uids --profile-session --profile-cpu-batches --pairs 3
```

For the original workload use `--input ./contamination-run/input.parquet --output ./bts-band-columns-original` and omit `--prepared-uids`. This assigns consecutive UIDs to the original records.

### Band column replay results

All timings in the table are medians.

| Input rows | Full wall time | Input rows/s | MinHash wall time | MinHash worker CPU | Max sampled peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 35,189 | 13.099 → 12.809 s | 2,686 → 2,747 | 5.123 → 4.954 s | 9.344 → 8.422 s | 3,763 → 3,711 MiB |
| 105,567 | 21.743 → 20.559 s | 4,855 → 5,135 | 12.311 → 11.270 s | 31.453 → 27.297 s | 3,997 → 3,961 MiB |

With 35,189 input rows, median throughput changed by +2.3%. The patch finished faster in 2 of the three pairs. The paired wall-time differences ranged from -0.427 to +0.144 seconds. With 105,567 input rows, median throughput changed by +5.8%. The patch finished faster in 3 of the three pairs. The paired wall-time differences ranged from -1.632 to -0.844 seconds. The process-tree RSS sampler missed 4 samples across the full sessions. The RSS column reports the largest observed peak per revision and workload.

All 12 full-session exports matched the expected 33,305 records byte for byte, including input order. The signed and unsigned integration fixtures each passed one before-and-after pair on two Ray nodes running on the same Windows host. Every 12,288-row session matched its independent 4,096-row oracle and placed both union-find actors and edge buffers across the two nodes. The focused suite passed 30 tests on the standalone change and 44 on the combined branch, with three deselected in each.

Repeat the signed and unsigned two-node runs from the earlier UID replay section with `--before ../bts-stack-71eab38 --after ../bts-stack-3754874 --pairs 1`. Use a fresh output directory for each layout. [Per-run measurements, actor placement and output checksums](results-ray-minhash-bts-band-columns.json)

### Replay the public recipe with automatically assigned UIDs

Use the 33,305 distinct retained records from the preceding original input replay as the reference. The benchmark repeats each record three times with the same complete payload, adds 999 copies of one empty document, and shuffles the resulting 100,914 rows with a fixed seed. The independent expected export contains each reference record and one empty record. Every exported column participates in the comparison.

The runner starts a fresh four-CPU Ray instance per arm and invokes the normal `tools/process_data.py` entry point with a `ray_bts_minhash_deduplicator` recipe. The timer includes recipe loading, assignment of UIDs, intermediate Parquet writing and reading, merge, filtering, final Parquet export and Ray shutdown. The exported record multiset and the observed Parquet read order are hashed separately. Exact input copies can be represented by any one copy when Ray assigns UIDs.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../main-0bb1066 --after ../band-columns-b3de762 \
  --reference ./bts-band-columns-original/arm-0-before/retained.jsonl \
  --output ./bts-band-columns-public-recipe --read-blocks 16 --pairs 3
```

### Public recipe results

| Measurement | Main | Band columns |
| --- | ---: | ---: |
| Median full recipe wall time | 21.413 s | 19.871 s |
| Input rows per second at the median | 4,713 rows/s | 5,078 rows/s |
| Median logged MinHash phase | 11.115 s | 9.964 s |
| Maximum sampled process-tree RSS | 4,104 MiB | 4,045 MiB |

Across three alternating pairs, median throughput changed by +7.8%. The patch finished faster in 3 pairs. The paired wall-time differences ranged from -1.542 to -0.430 seconds. The process-tree RSS sample miss count was 1.

All six exports matched the expected 33,306 records after sorting complete records. The six unsorted Parquet reads had 4 distinct order checksums. The 1,635-row smoke test also matched its independent 513-record export in both arms. Its one pair took 11.595 seconds on main and 11.768 seconds with band columns.

[Per-run results](results-ray-minhash-bts-public-recipe.json)

### Replay 64 bands under a small object store

Use explicit bands of four rows each and 256 permutations. First replay the original 35,189 query rows on main with stable input UIDs. The two main sessions use the same configuration and must return the same 24,488 records in the same order. Use one of those retained exports as the reference for the exact-copy workload.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --after ../main-0bb1066 \
  --input ./contamination-run/input.parquet --output ./bts-wide-band-reference \
  --read-blocks 16 --union-find-actors 4 --band-layout 64 4 --pairs 1

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../main-0bb1066 --after ../band-columns-b3de762 \
  --reference ./bts-wide-band-reference/arm-0-before/retained.jsonl \
  --output ./bts-wide-band-recipe --read-blocks 16 --band-layout 64 4 \
  --attachment-bytes 4096 --object-store-mib 96 --spill-stats --pairs 3
```

The full recipe runs on 74,463 input rows with automatic UIDs. The three copies of each reference document share the same payload. The workload adds 999 empty rows and a deterministic 4 KiB ASCII field to every record, including the empty record. Ray's cumulative spill and restore counters cover the whole recipe. Sort the complete exported records, including attachments, to check them against the 24,489-record oracle.

The producer-only probe uses 64 bands, prepared signatures and an empty document every 127 rows. It captures the keys and UIDs each actor would receive, including their order within each partition, and compares every partition digest against main. Run it on Windows to capture the OS-reported peak working set before checksum verification, with no Ray transport or actor-side union work in the measured section.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_band_memory.py \
  --before ../main-0bb1066 --after ../band-columns-b3de762 \
  --output ./bts-wide-band-producer --rows 4096 65536 --partitions 4 --pairs 3
```

#### Constrained recipe and producer results

| Full recipe measurement | Main | Band columns |
| --- | ---: | ---: |
| Median wall time | 50.751 s | 41.602 s |
| Input rows per second at the median | 1,467 | 1,790 |
| Median logged MinHash phase | 37.142 s | 28.085 s |
| Maximum sampled process-tree RSS | 5,993 MiB | 5,635 MiB |
| Median spilled volume | 838 MiB | 782 MiB |
| Median restored volume | 628 MiB | 641 MiB |

At 74,463 input rows, median throughput changed by +22.0% and wall time was lower in 3 of 3 pairs. Paired differences were -10.069 to -8.049 seconds. The process-tree RSS sample miss count was 0. All six exports matched the same 24,489 complete records after sorting, including every attachment. The spill and restore counters cover the whole recipe.

| Producer input rows | Peak above starting RSS, main → band columns | Packing and routing elapsed |
| ---: | ---: | ---: |
| 4,096 | 35.5 MiB → 19.1 MiB | 0.112 s → 0.028 s |
| 65,536 | 544.0 MiB → 297.1 MiB | 1.780 s → 0.512 s |

Both producer workloads matched key and UID digests in every partition in all three pairs. Windows reports the peak working set from process start, so the values include any earlier setup peak. Peak measurements precede checksum verification.

[Per-run results and partition digests](results-ray-minhash-bts-wide-bands.json)

### Compare band columns in isolation and in the combined Ray MinHash changes

Reuse the 74,463-row Parquet from the high-band public recipe. The stable-UID benchmark assigns consecutive UIDs in input order. Each external ID represents exact copies with the same text and attachment, so the first row for each ID is the independent representative. Write it in first-occurrence order to check both the full payload and export order.

```python
import json
import pyarrow.parquet as pq

source = pq.read_table("./bts-wide-band-recipe/input.parquet")
first = {}
for index, doc_id in enumerate(source["id"].to_pylist()):
    first.setdefault(doc_id, index)
with open("./bts-wide-band-expected.jsonl", "w", encoding="utf-8", newline="\n") as out:
    for batch in source.take(list(first.values())).to_batches(max_chunksize=512):
        for row in batch.to_pylist():
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
```

The four revisions are main `0bb1066`, the standalone band-column change `b3de762`, the combined #1291–#1296 changes `71eab38`, and the combined #1291–#1297 changes `3754874`. Each revision runs in each launch position once. The paired comparisons measure the band-column change against both baselines. This runs the stable-UID operator, while the prior recipe experiment measures automatic UID assignment and its intermediate Parquet round trip.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-0bb1066 --variant band-columns ../band-columns-b3de762 \
  --variant previous-stack ../bts-stack-71eab38 --after ../bts-stack-3754874 \
  --input ./bts-wide-band-recipe/input.parquet --expected-export ./bts-wide-band-expected.jsonl \
  --output ./bts-wide-combined-ablation --object-store-mib 96 --read-blocks 16 \
  --union-find-actors 4 --band-layout 64 4 --profile-session --profile-cpu-batches --spill-stats --pairs 4
```

#### Four-revision results

| Measurement | Main | #1297 alone | #1291–#1296 | #1291–#1297 |
| --- | ---: | ---: | ---: | ---: |
| Full wall time | 50.771 s | 40.660 s | 46.735 s | 38.398 s |
| Input rows per second | 1,467 | 1,831 | 1,593 | 1,939 |
| MinHash phase | 39.475 s | 29.399 s | 37.148 s | 27.925 s |
| Summed MinHash worker CPU | 35.109 s | 25.562 s | 32.742 s | 24.008 s |
| Merge phase | 2.157 s | 2.253 s | 1.679 s | 1.772 s |
| Filter consumption | 1.580 s | 1.403 s | 0.575 s | 0.958 s |
| Summed filter worker CPU | 0.273 s | 0.258 s | 0.133 s | 0.125 s |
| Maximum sampled process-tree RSS | 5,306 MiB | 5,207 MiB | 5,094 MiB | 5,027 MiB |
| Spilled volume | 958 MiB | 963 MiB | 691 MiB | 674 MiB |
| Restored volume | 655 MiB | 655 MiB | 681 MiB | 670 MiB |

On main, adding band columns changed median throughput by +24.9%. Paired wall-time changes ranged from -11.379 to -9.489 seconds. On #1291–#1296, adding band columns changed median throughput by +21.7%. Paired wall-time changes ranged from -9.450 to -7.966 seconds. Compared with main, the combined changes changed median throughput by +32.2%. Paired wall-time changes ranged from -14.521 to -11.396 seconds. Median filtered-result consumption changed from 0.575 to 0.958 seconds when band columns were added to #1291–#1296. This timer includes waiting for filtered Ray blocks.

All 16 sessions exported the expected 24,489 records byte for byte, including attachments and input order. The process-tree RSS sample miss count was 2. The spill and restore volumes cover the whole session. The worker CPU samples accounted for every input row in both profiled stages.

[Per-run results and output digests](results-ray-minhash-bts-wide-band-ablation.json)

### Diagnose filtered-result consumption

Compare the two combined revisions on the same 74,463-row Parquet and ordered 24,489-row oracle used above. The observed interval starts immediately before Ray's `take_all()` and ends when all retained rows reach the driver. Capture the Ray iterator timers, filter-worker intervals, map task submission logs and cluster object-store counters immediately before and after that interval. The two counter reads and the iterator stats read sit outside the measured interval.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../bts-stack-71eab38 --after ../bts-stack-3754874 \
  --input ./bts-wide-band-recipe/input.parquet --expected-export ./bts-wide-band-expected.jsonl \
  --output ./bts-filter-phases-96 --object-store-mib 96 --read-blocks 16 \
  --union-find-actors 4 --band-layout 64 4 --profile-session --profile-filter-consumption \
  --spill-stats --pairs 2
```

Repeat with `--object-store-mib 512 --output ./bts-filter-phases-512`. The two settings change the local Ray object-store allocation while the data, operator settings, block count and actors stay fixed. The original four paired sessions also provide archived Ray task-submission metrics. The filter-worker CPU totals, submission interval and iterator waits measure different activity and can overlap.

#### Filter-phase results

The earlier four paired changes in filtered-result consumption ranged from -0.877 to +0.898 seconds. Across those eight sessions, first-to-last map submission ranged from 0.467 to 1.412 seconds. Ray's summed task completion time excluding its measured backpressure ranged from 0.156 to 0.181 seconds.

| Object store | Revision | Consume filtered result | First-to-last logged submit | Summed filter-worker CPU | Restored during consumption | Iterator blocked |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 96 MiB | #1291–#1296 | 1.131 s | 1.080 s | 0.125 s | 345 MiB | 0.927 s |
| 96 MiB | #1291–#1297 | 1.754 s | 1.700 s | 0.180 s | 351 MiB | 1.550 s |
| 512 MiB | #1291–#1296 | 0.312 s | 0.264 s | 0.141 s | 0 MiB | 0.121 s |
| 512 MiB | #1291–#1297 | 0.307 s | 0.260 s | 0.211 s | 0 MiB | 0.124 s |

At 96 MiB, adding band columns changed the median consumption time by +0.623 s. The median Ray iterator block time changed by +0.622 s and summed filter-worker CPU time by +0.055 s. In the second pair, both revisions restored the same number of bytes while their consumption times differed by 1.061 s. At 512 MiB, every filter-consumption interval recorded zero restores. The medians were 0.312 and 0.307 s. These controls place the main observed difference in iterator waits under object-store pressure.

All eight control sessions exported the same 24,489 complete records byte for byte. Each table cell is the median of two fresh Ray sessions. The iterator, worker and scheduler timers can overlap. One 512 MiB session omitted an interior submission in the Ray log. Object-store deltas are cluster-wide observations bounded by the filter-consumption timer.

[Per-run measurements and output checksums](results-ray-minhash-filter-consumption-phases.json)

## Bound token storage in standalone word MinHash

The standalone operator previously kept a full token list for the space and punctuation tokenizers while folding MinHash shingles in bounded blocks. On long documents, the patch splits literal spaces in bounded character slices and consumes punctuation tokens through the regex iterator. Only the overlap needed for the next shingle crosses token blocks. Literal spaces continue to be the sole separator in space mode, and punctuation mode keeps empty tokens between consecutive delimiters.

Use main `0bb1066`, the candidate `e00bae1`, and the same multilingual query Parquet from the earlier contamination input preparation. The isolated Windows benchmark concatenates texts in input order. The punctuation fixture translates ASCII spaces to Chinese commas to model a delimiter-heavy document. The timer covers the production standalone `compute_hash()` with 128 permutations and five-token shingles. The reported process peak is the OS working-set maximum, including process setup.

```bash
python benchmarks/document_minhash/benchmark_word_token_streaming.py \
  --before ../main-0bb1066 --after ../word-tokens-e00bae1 \
  --source ./contamination-run/input.parquet --output ./word-shingle-memory \
  --sizes 32768 1048576 4194304 --pairs 3
```

Use the resulting `space.txt` and `punctuation.txt` to build the full CLI inputs. Each has eight 524,288-character originals and two exact text copies with distinct IDs. Run both files with two workers and enable duplicate tracing through the existing benchmark harness.

```python
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

folder = Path("./word-shingle-memory")
for mode in ("space", "punctuation"):
    with (folder / f"{mode}.txt").open(encoding="utf-8", newline="") as stream:
        texts = [stream.read(524288) for _ in range(8)]
    rows = [{"id": f"{mode}-{i}", "domain": "multilingual", "text": text} for i, text in enumerate(texts)]
    rows += [{**rows[i], "id": f"{mode}-{i}-copy"} for i in (1, 5)]
    pq.write_table(pa.Table.from_pylist(rows), folder / f"{mode}-e2e.parquet", row_group_size=1)
```

```bash
python benchmarks/document_minhash/benchmark_permutation.py \
  --before ../main-0bb1066 --after ../word-tokens-e00bae1 \
  --input ./word-shingle-memory/space-e2e.parquet --output ./word-shingle-cli-space \
  --tokenization space --groups 1 --workers 2 --pairs 3
```

Repeat with `--tokenization punctuation --input ./word-shingle-memory/punctuation-e2e.parquet --output ./word-shingle-cli-punctuation`.

### Word MinHash results

The isolated table shows medians of three alternating pairs. Each fresh process computes all 128 permutations and captures the complete band digest. Peak working set includes process setup and reading the input text. All 36 measurements matched the expected band digests.

| Tokenization | Characters | Peak working set, main → patch | Compute time, main → patch |
| --- | ---: | ---: | ---: |
| space | 32,768 | 189.9 MiB → 189.7 MiB | 0.011 s → 0.010 s |
| space | 1,048,576 | 211.1 MiB → 204.2 MiB | 0.311 s → 0.294 s |
| space | 4,194,304 | 244.6 MiB → 215.4 MiB | 1.229 s → 1.153 s |
| punctuation | 32,768 | 192.7 MiB → 193.0 MiB | 0.014 s → 0.014 s |
| punctuation | 1,048,576 | 212.2 MiB → 203.7 MiB | 0.416 s → 0.419 s |
| punctuation | 4,194,304 | 251.3 MiB → 214.4 MiB | 1.663 s → 1.672 s |

| Tokenization | Whole CLI wall time, main → patch | Median sampled process-tree peak, main → patch |
| --- | ---: | ---: |
| space | 8.220 s → 7.968 s | 946.5 MiB → 942.5 MiB |
| punctuation | 8.189 s → 8.238 s | 942.7 MiB → 936.2 MiB |

Each CLI input has eight 524,288-character originals and two exact copies. Both modes used two workers. All 12 complete sessions retained the expected eight original records in order. The two duplicate pairs and their full trace files matched byte for byte within each mode.

[Per-run measurements and output digests](results-minhash-word-token-streaming.json)

### Reuse the word-token iterator in Ray BTS MinHash

The integration base `361a675` contains the combined Ray changes from #1291–#1297 and the standalone iterator from #1298. Revision `b4c4e5b` connects that iterator to the CPU Ray BTS space and punctuation paths for long documents. Both revisions use the same Ray MinHash folding and band transport. The isolated run invokes the production `calc_minhash()` on one Arrow document. It captures the full band messages in process, including the band prefix, before transport.

```bash
python benchmarks/document_minhash/benchmark_word_token_streaming.py \
  --operator ray --before ../ray-word-base-361a675 --after ../ray-word-b4c4e5b \
  --source ./contamination-run/input.parquet --output ./ray-word-memory \
  --sizes 1048576 4194304 --pairs 3
```

Reuse the same two ten-record Parquet files from the standalone recipe. For each file, write the first eight full records to an expected JSONL file in their original order. Serialize each record using sorted keys and UTF-8 with LF newlines. The following session includes four local Ray CPUs, two union-find actors, four reader blocks, input reading, hashing, the merge, filtering and export.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../ray-word-base-361a675 --after ../ray-word-b4c4e5b \
  --input ./word-shingle-memory/space-e2e.parquet --expected-export ./space-ray-expected.jsonl \
  --output ./ray-word-space --tokenization space --read-blocks 4 --union-find-actors 2 \
  --object-store-mib 256 --profile-session --profile-cpu-batches --pairs 3
```

Repeat with `--tokenization punctuation --input ./word-shingle-memory/punctuation-e2e.parquet --expected-export ./punctuation-ray-expected.jsonl --output ./ray-word-punctuation`.

#### Ray word-token results

| Tokenization | Characters | Peak working set, before → after | Ray hashing call, before → after |
| --- | ---: | ---: | ---: |
| space | 1,048,576 | 216.8 MiB → 212.9 MiB | 0.272 s → 0.255 s |
| space | 4,194,304 | 316.5 MiB → 288.1 MiB | 1.102 s → 1.012 s |
| punctuation | 1,048,576 | 225.1 MiB → 222.1 MiB | 0.364 s → 0.368 s |
| punctuation | 4,194,304 | 318.0 MiB → 286.6 MiB | 1.429 s → 1.440 s |

| Tokenization | End-to-end session, before → after | Median sampled process-tree peak, before → after |
| --- | ---: | ---: |
| space | 9.219 s → 9.163 s | 2791.5 MiB → 2787.0 MiB |
| punctuation | 9.702 s → 9.675 s | 2811.3 MiB → 2822.2 MiB |

Each table uses medians of three paired runs. All 24 isolated measurements matched the complete band messages. The isolated process peak includes text and Arrow input setup. All 12 Ray sessions returned the expected eight records byte for byte, including their order. The measured session includes Ray startup and shutdown. The combined checkout passed 45 focused tests, with three larger operator tests deselected.

[All paired measurements and digests](results-ray-minhash-word-token-streaming.json)

### Run long word-tokenized documents concurrently in Ray

The concurrent fixture uses four disjoint 1,048,576-character excerpts from the same multilingual source. It repeats each excerpt to produce one 4,194,304-character document and appends exact copies of two originals. The punctuation fixture uses CJK commas at the same positions as ASCII spaces in the space fixture. The expected export contains the four complete originals in input order.

```bash
python benchmarks/document_minhash/make_ray_word_concurrent_fixture.py \
  --source ./contamination-run/input.parquet --output ./ray-word-concurrent-fixture

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../ray-word-base-361a675 --after ../ray-word-b4c4e5b \
  --input ./ray-word-concurrent-fixture/space.parquet \
  --expected-export ./ray-word-concurrent-fixture/space.expected.jsonl \
  --output ./ray-word-concurrent-space --tokenization space --read-blocks 6 \
  --union-find-actors 2 --object-store-mib 256 --profile-session \
  --profile-minhash-workers --spill-stats --pairs 3
```

Repeat with `--tokenization punctuation --input ./ray-word-concurrent-fixture/punctuation.parquet --expected-export ./ray-word-concurrent-fixture/punctuation.expected.jsonl --output ./ray-word-concurrent-punctuation`. The local Ray cluster has four CPU slots. The profiler records per-call intervals and reads the Windows worker peak working set immediately after each call. Worker peak working sets are lifetime maxima. The driver separately samples RSS across the process tree for the full session.

For the larger-store control, rerun both commands with `--object-store-mib 512 --pairs 2` and fresh output directories. Keep the worker count, input and hashing parameters fixed. The spill and restore measurements are cumulative Ray object-store counters for each full session.

#### Concurrent long-document results

| Object store | Tokenization | Highest active worker peak | Full process-tree peak | Complete session |
| ---: | --- | ---: | ---: | ---: |
| 256 MiB | space | 675.4 MiB → 645.8 MiB | 4042.5 MiB → 4280.1 MiB | 11.807 s → 11.216 s |
| 256 MiB | punctuation | 696.1 MiB → 662.9 MiB | 4478.2 MiB → 4450.5 MiB | 12.907 s → 12.913 s |
| 512 MiB | space | 674.8 MiB → 645.9 MiB | 3613.0 MiB → 3545.3 MiB | 10.808 s → 10.518 s |
| 512 MiB | punctuation | 735.8 MiB → 702.6 MiB | 3617.1 MiB → 3589.4 MiB | 12.829 s → 12.597 s |

Values are medians across three alternating pairs at 256 MiB and two pairs at 512 MiB for each tokenizer. Each run reached four overlapping MinHash calls. Ray recorded object spilling in 12 of 12 runs at 256 MiB and 0 of 8 runs at 512 MiB. All twenty runs retained the same four complete originals byte for byte, including their order.

[Paired session records](results-ray-minhash-word-concurrency.json)

### Replay mixed short and long documents through the public recipe

Use the two checkouts from the Ray word-token comparison. Prepare the original 35,189-row Parquet and include the long records in six evenly spaced positions.

```bash
python benchmarks/document_minhash/make_ray_word_concurrent_fixture.py \
  --source ./contamination-run/input.parquet --output ./ray-word-mixed-fixture --with-background

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../ray-word-base-361a675 --after ../ray-word-b4c4e5b \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./ray-word-mixed-512 \
  --tokenization space --object-store-mib 512 --read-blocks 16 --spill-stats --pairs 3
```

Repeat with `--object-store-mib 256` and a fresh output directory. Use the same runtime dependencies in both arms. These Windows runs used Python 3.12.14, Ray 2.52.0, NumPy 2.2.6, PyArrow 26.0.1, SciPy 1.14.1, and grpcio 1.78.0 for the Ray spill probe. The first pilot installed SciPy and its spill probe failed because grpcio was absent. That pilot's timings are excluded. The measured runs used the pinned dependencies and the same input file.

The public `tools/process_data.py` Ray recipe uses automatic UIDs and writes a Parquet export. The input interleaves six 4,194,304-character records, including two exact-text copies, among the original 35,189 query records. Both arms use four local Ray CPUs, four union-find actors, and 16 configured input blocks. The session timer includes Ray startup and shutdown. The operator’s MinHash stage includes the intermediate Parquet write. Each table row reports the median of three alternating before/after pairs. Time is in seconds and memory and spilled volume are in MiB.

| Object store | Complete session (s) | Rows/s | MinHash stage (s) | Sampled process-tree peak (MiB) | Spill volume (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 MiB | 18.863 → 18.413 | 1866 → 1911 | 7.146 → 6.810 | 4266.6 → 4257.7 | 0.0 → 0.0 |
| 256 MiB | 19.412 → 18.004 | 1813 → 1955 | 7.142 → 6.649 | 4209.1 → 4255.9 | 0.0 → 0.0 |

All 12 measured exports matched the same 17,503 complete records after sorting. The four expected long originals matched their independent fixture character for character in every export. The observed Parquet read order also matched in all sessions. The process-tree RSS sampler missed 2 samples across both campaigns.

[Per-run measurements and digests](results-ray-minhash-word-mixed-recipe.json)

### Verify checkpoint isolation for chained Ray MinHash stages

Use upstream main `0bb1066` and the isolation patch `89147a1` in separate checkouts. The runner starts each recipe with a fresh four-CPU Ray session. These runs used Windows, Python 3.12.14, and Ray 2.52.0.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_checkpoints.py \
  --before ../checkpoint-main --after ../checkpoint-isolation --output ./checkpoint-replay
```

The public Ray recipe runs text MinHash, whitespace normalization, and text MinHash again. Its 16,384 input rows contain four exact copies of each of 4,096 documents. The oracle checks all normalized text and IDs. On main, all three runs exported 20,480 records, including 16,384 stale records with their original tabs. All three patched runs exported the 4,096 expected normalized records. The Ray executor removed its job-scoped temporary directory after export in all six runs.

On 35,195 mixed-length rows, all eight single-stage control sessions exported the same 17,503 complete records. The observed Parquet read order also matched. Three alternating pairs measured median full-session times of 18.165 s on main and 18.448 s with the patch. Use the earlier mixed short and long recipe command with these two checkouts and omit `--spill-stats`. The exploratory pair at the same settings appears separately in the JSON.

One candidate launch from the initial chained campaign failed during local Windows Raylet startup. We used a fresh campaign for the published comparison. One launch of the single-stage control timed out during Ray initialization. We preserved the five completed measurements and retried the failed launch with the same input and settings. Wall time covers separate full sessions. The baseline exports different data in the chained recipe, so those wall times describe different output workloads.

[Per-run output counts, checksums, and timings](results-ray-minhash-checkpoint-isolation.json)

### Replay repeated calls with overlapping UID ranges

Use the initial #1299 checkout `89147a1` and the actor isolation checkout `d75253b`. The runner generates the input and full-record oracles and compares Fresh/Reuse sessions in alternating launch order.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_run_state.py \
  --before ../checkpoint-89147a1 --after ../checkpoint-d75253b \
  --output ./run-state-provided --mode provided --pairs 3
```

Repeat with `--mode assigned` and a new output directory. The measured runs used Windows, Python 3.12.14, and Ray 2.52.0.

The two-node smoke check uses `run-state-provided/input-0.parquet`. Produce the expected JSONL by keeping the first complete record for each `id` in source order and omitting `__dj__uid`. Serialize the rows with sorted keys, UTF-8, and LF line endings.

```bash
python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../checkpoint-89147a1 --after ../checkpoint-d75253b \
  --input ./run-state-provided/input-0.parquet --expected-export ./two-local-expected.jsonl \
  --output ./run-state-two-local --prepared-uids --read-blocks 8 --local-nodes 2 \
  --union-find-actors 2 --object-store-mib 512 --profile-session --pairs 1
```

Each complete session processed 16,384 and 32,768 input records in a four-CPU Ray cluster. The two source files reuse UID ranges, with different positions for the exact copies. The application created both lazy results and then exported the second result before the first.

| UID source | Previous patch, fresh operator per call | Current patch, one reused operator |
| --- | ---: | ---: |
| Provided | 13.496 s | 13.239 s |
| Assigned | 14.680 s | 14.573 s |

All 12 sessions matched the two complete-record oracles, retaining 4,096 and 8,192 exact payloads. The table reports end-to-end medians of three alternating pairs for each UID mode. The comparison recorded 0 local Ray startup retries. The table contains successful attempts.

A two-node smoke check on the same Windows host also matched the independent export and verified both union-find and edge-buffer placement across both Ray nodes.

[Per-session records](results-ray-minhash-run-state.json)

### Replay Ray MinHash runtime fallback after a completed merge

Use checkouts `89147a1` and `3bc88b0`. The runner creates the fixture and runs each UID mode with the previous operator, the fixed operator with fallback, and the fixed operator without injection. The replay uses Windows, Python 3.12.14 and Ray 2.52.0.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_fallback.py \
  --before ../checkpoint-89147a1 --after ../checkpoint-3bc88b0 --output ./minhash-fallback-replay
```

A probe raises on the driver immediately after the first MinHash merge completes. The public Ray dataset wrapper then invokes its existing runtime-environment fallback. The probe records the overlap among four union-find and edge-buffer actors, checks restoration of the operator runtime configuration, and uses the executor’s temporary-directory cleanup.

Both previous-operator retries reused all four actors and failed with `TypeError`. Both patched retries used fresh actors and matched the control Parquet exports record for record. Each workload contained 16,384 synthetic input rows, with 4,096 expected records. All six sessions removed the job’s temporary directory and restored the runtime configuration. The single-run wall times show the cost of the deliberately failed first attempt.

| UID source | Previous operator after injection | Patched fallback | Patched control |
| --- | --- | --- | --- |
| Assigned | `TypeError` | 4,096 records, 13.218 s | 4,096 records, 9.634 s |
| Provided | `TypeError` | 4,096 records, 11.507 s | 4,096 records, 8.837 s |

[Session records and digests](results-ray-minhash-runtime-fallback.json)

### Replay Ray MinHash task retries with committed UIDs

Use main `0bb1066` and the retry patch `34c5325` in separate checkouts. The measured CPU runs used Windows, Python 3.12.14, and Ray 2.52.0.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../retry-main --after ../retry-patch --output ./ray-minhash-task-retry
```

Reuse the earlier mixed short and long Parquet file and the public recipe runner for the normal-path comparison.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-main --after ../retry-patch \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./ray-minhash-retry-normal \
  --tokenization space --object-store-mib 512 --pairs 3
```

The fault test explicitly enables a Ray task retry after a 1,024-row hashing task has sent bands. On 16,384 input rows, main reallocated the task’s UIDs and silently lost 256 of 4,096 exact-copy groups. The patch reused the exact same UIDs and exported all 4,096 expected records.

The ordinary CPU Ray recipe processed 35,195 mixed-length records in three alternating pairs. Every export contained the same 17,503 complete records in the same observed Parquet read order. Median complete session time changed from 18.796 s to 19.378 s (+3.1%), including startup and shutdown. The MinHash stage, including intermediate I/O, changed from 6.774 s to 8.978 s. Median sampled process-tree peak was 4230.3 MiB and 4140.6 MiB, with 2 missed samples across all six sessions.

The performance replay uses the original test revision. The subsequent fixture change places temporary test checkpoints under the shared repository checkout for multi-container CI. Measurements cover CPU execution. Native cuDF execution remains to be validated.

[Per-run results and checksums](results-ray-minhash-task-retry.json)

### Compare Ray UID checkpoint row groups and write bundling

Use the original retry draft `4b71603`, the write-bundling experiment `cd1ba58`, and the row-group-only experiment `5738e8e`. The runs used Windows, Python 3.12.14, and Ray 2.52.0. Reuse the mixed-length fixture and the wide 256-permutation recipe above.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-draft --after ../retry-row-groups \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./uid-row-groups-mixed \
  --tokenization space --object-store-mib 512 --checkpoint-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-draft --after ../retry-row-groups \
  --input ./bts-wide-band-recipe/input.parquet --output ./uid-row-groups-wide \
  --band-layout 64 4 --object-store-mib 512 --checkpoint-stats --spill-stats --pairs 2
```

Repeat with `--after ../retry-bundling` and new output directories. The first uninstrumented mixed-length bundling run omits `--checkpoint-stats`. Its upstream main control uses `--before ../retry-main` and includes `--checkpoint-stats`. Use the task-retry command above for the two fault replays.

Compare `min_rows_per_file=1024`, which changes Ray write bundling and Arrow row-group sizing, with `row_group_size=1024`, which changes the Arrow row groups within each existing write task. Every arm keeps the committed-UID design except the upstream main control. The table reports medians of three alternating pairs on the mixed-length fixture and two pairs on the wide fixture.

| Workload and change | Full session (s) | MinHash stage (s) | Peak process-tree RSS (MiB) | Checkpoint files | Spilled (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 35,195 rows, draft → write bundling | 18.797 → 15.720 | 8.774 → 6.602 | 4,262.7 → 4,405.2 | — | — |
| 35,195 rows, main → write bundling | 17.635 → 16.039 | 6.479 → 6.712 | 4,100.1 → 4,328.7 | 3 → 3 | — |
| 74,463 rows, draft → write bundling | 31.264 → 32.422 | 17.395 → 17.644 | 6,951.5 → 7,834.2 | 24 → 24 | 635.9 → 1,216.3 |
| 35,195 rows, draft → row groups only | 18.826 → 15.670 | 8.614 → 6.439 | 4,196.1 → 4,429.1 | 3 → 3 | — |
| 74,463 rows, draft → row groups only | 31.249 → 31.588 | 17.650 → 17.571 | 6,957.7 → 6,779.1 | 24 → 24 | 628.7 → 606.2 |

The row-group-only mixed replay changed the checkpoint from 140 → 36 row groups with median sizes of 256 → 1,024 rows. All mixed exports matched 17,503 complete records and read order. Every wide export matched the same 24,489 complete records as a multiset. The wide sessions produced 6 distinct ordered digests. Both layout changes also preserved the retried task’s UIDs and all 4,096 expected fault-fixture records.

[Paired and injected-failure records](results-ray-minhash-checkpoint-layout.json)

### Run Ray MinHash checkpoint isolation and task retry together

Compare the checkpoint isolation PR head `da4b7f3` with the integration revision `db6d232`. The latter combines per-invocation actor and checkpoint isolation with task retries that reuse committed UIDs and 1,024-row CPU checkpoint groups.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_checkpoints.py \
  --before ../checkpoint-isolation --after ../checkpoint-and-retry \
  --output ./ray-minhash-checkpoint-and-retry --documents 8192 \
  --object-store-mib 256 --pairs 3
```

The public CPU recipe passes 32,768 synthetic input rows through automatic-UID MinHash, whitespace normalization, automatic-UID MinHash, and Parquet export. All six runs matched the same 8,192 complete expected records as a multiset, and the executor removed both stages' checkpoint files. Three alternating pairs on Windows with Ray 2.52.0 measured median complete session times of 14.941 s with isolation and 15.178 s with both changes (+1.6%).

The [integration regression](https://github.com/apex-mochen/data-juicer/blob/8bf2b80128cce508760cb37dc6cb72b27a52f487/tests/ops/deduplicator/test_ray_bts_minhash_deduplicator.py#L483) starts a second run on the same operator before consuming the first result. The second run retries after sending bands. Both outputs match their full-record oracles on the integration branch. The isolation-only control allocated different UIDs to the retry. The retry-only control hit the first run's squeezed union-find state during the second merge. With both changes, the focused suite passed 23 tests, and six isolation and retry cases passed on two local Ray nodes.

With a local Ray cluster running, execute the combined scenario from the integration checkout.

```bash
python -m pytest -q tests/ops/deduplicator/test_ray_bts_minhash_deduplicator.py \
  -k task_retry_in_second_run_preserves_the_first_lazy_result
```

[Per-session times and checksums](results-ray-minhash-combined-guards.json)

### Run CPU band columns with isolated checkpoints and task retries

Compare the integration revision `8bf2b80` above with `cd1aa2a`, which adds the columnar CPU band transport from #1297. Both revisions retain the per-invocation checkpoint directories, committed UIDs and 1,024-row CPU checkpoint groups. Use the same Parquet files from the earlier wide-band and mixed-length recipes.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../checkpoint-and-retry --after ../checkpoint-band-columns \
  --input ./bts-wide-band-recipe/input.parquet --output ./guarded-band-wide \
  --read-blocks 16 --band-layout 64 4 --object-store-mib 512 --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../checkpoint-and-retry --after ../checkpoint-band-columns \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./guarded-band-mixed \
  --read-blocks 16 --tokenization space --object-store-mib 512 --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../checkpoint-and-retry --after ../checkpoint-band-columns \
  --output ./guarded-band-fault
```

The measured sessions use four Ray CPUs and four union-find actors for the public recipes. The spill probe uses grpcio 1.78.0 in both arms. If it is installed outside the benchmark environment, pass its directory to `--extra-pythonpath` for both recipe commands. The end-to-end timers include startup and shutdown.

| Input | Median wall time | Input throughput | MinHash time | Median peak process-tree RSS | Median spilled / restored |
| --- | ---: | ---: | ---: | ---: | ---: |
| 74,463 rows, 64 bands, 4 KiB attachments | 31.997 → 29.071 s | 2,327 → 2,561 rows/s | 17.932 → 14.153 s | 7,055 → 7,175 MiB | 671 / 288 → 644 / 377 MiB |
| 35,195 rows, mixed short and long documents | 15.773 → 16.049 s | 2,231 → 2,193 rows/s | 6.607 → 6.531 s | 4,359 → 4,371 MiB | 0 / 0 → 0 / 0 MiB |

The wide case was faster in all three pairs, by 1.83 to 3.58 s. Its highest sampled process-tree RSS was 7,340 MiB before and 7,524 MiB after. The mixed case was faster in two pairs and slower in one. Each workload matched its earlier input checksum and complete-record output checksum in all six runs. The wide workload retained 24,489 records, including the full attachments, with five distinct Parquet read orders across the six runs. The mixed workload retained 17,503 records with one observed read order. One mixed session hit an occupied Ray runtime environment agent port before Data-Juicer began processing. The replay retained the completed pair and reran the missing session with the same settings.

The separate 16,384-row fault replay injects a task failure after its 1,024 rows have submitted bands. Both revisions reused the original UIDs and exported all 4,096 expected records.

[Paired measurements and fault replay](results-ray-minhash-checkpoint-band-columns.json)

### Compare direct partition scans with stable sorting for CPU bands

The baseline `290b3c8` uses the columnar band transport from #1297, plus checkpoint isolation and committed UIDs. The experiment `794d19c` computes owner IDs directly from the band words. Up to four partitions use an ordered scan per partition. Larger configurations still use a stable sort.

```bash
for partitions in 1 4 8; do
  python benchmarks/document_minhash/benchmark_ray_bts_band_memory.py \
    --before ../checkpoint-band-columns --after ../band-partition-scan \
    --output "./band-scan-${partitions}" --partitions "$partitions" \
    --rows 4096 65536 --pairs 3
done
```

The local producer probe uses prepared 256-permutation signatures and 64 bands. The probe retains the emitted columns to verify exact key and UID order for every partition. Its timer and peak working set cover signature packing and routing. Ray transport and actor-side merges are outside this probe.

| Input rows | Partitions | Producer median time | Median peak above starting RSS |
| ---: | ---: | ---: | ---: |
| 4,096 | 1 | 22.81 → 21.57 ms | 27.32 → 24.52 MiB |
| 65,536 | 1 | 376.46 → 357.38 ms | 403.66 → 387.83 MiB |
| 4,096 | 4 | 26.74 → 19.25 ms | 19.18 → 16.96 MiB |
| 65,536 | 4 | 507.53 → 320.00 ms | 296.97 → 256.79 MiB |
| 4,096 | 8 | 29.96 → 30.24 ms | 18.25 → 16.99 MiB |
| 65,536 | 8 | 587.71 → 551.09 ms | 279.42 → 263.24 MiB |

All pairs matched the ordered key and UID digests for each partition. Use the previous wide, mixed, and injected-task-retry commands with `290b3c8` as the baseline and `794d19c` as the candidate, with fresh output directories.

| Public CPU recipe | Full session median | Input throughput | Median peak process-tree RSS | Maximum sampled process-tree RSS | Median object-store spill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 74,463 wide records | 27.939 → 28.988 s | 2,665 → 2,569 rows/s | 7,167 → 7,056 MiB | 7,240 → 7,338 MiB | 616 → 673 MiB |
| 35,195 mixed-length records | 15.524 → 15.512 s | 2,267 → 2,269 rows/s | 4,375 → 4,309 MiB | 4,379 → 4,429 MiB | 0 → 0 MiB |

The wide workload was slower by 1.05 to 2.19 s in each of three alternating pairs. Ray's median logged checkpoint write changed from 2.58 to 2.72 s, the checkpoint read and hash tasks from 11.54 to 11.93 s, and the retained-row read and filter from 2.83 to 3.18 s. Those stage timings include scheduling and I/O. They show where extra elapsed time appeared, while the probe measures only CPU packing and routing.

All 12 recipe exports matched the earlier complete-record checksums, with 24,489 wide records and 17,503 mixed records. Both replay arms also reused the original UIDs after a 1,024-row task failed and retained all 4,096 expected records. The experiment passed 24 focused tests locally. The PR keeps the existing stable sort because the full wide recipe regressed.

[Per-run stage times, memory and checksums](results-ray-minhash-band-partition-scan.json)

### Reuse exact normalized text signatures within a Ray batch

Compare upstream `7994f38` with `d8a2024`. The CPU batch reuses the MinHash result for exactly equal text after the operator's lowercase and ignore-pattern steps. A batch can retain up to 4 MiB of text and signature objects, excluding dictionary storage. After the budget is exhausted, other texts are still hashed and checked. Every input UID still submits its own bands.

The shuffled fixture is the 100,914-row public recipe input prepared above. To evaluate duplicate locality, sort that same table by ID and write Parquet with the original row-group size. The sorted file has the same records and makes the three copies of each document adjacent.

```python
import pyarrow.parquet as pq

table = pq.read_table("bts-band-columns-public-recipe/input.parquet")
pq.write_table(table.sort_by("id"), "minhash-grouped-copy-input.parquet", row_group_size=1024)
```

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../main-7994f38 --after ../exact-signature-cache \
  --input ./bts-band-columns-public-recipe/input.parquet \
  --output ./exact-signature-shuffled --read-blocks 16 --object-store-mib 256 --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../main-7994f38 --after ../exact-signature-cache \
  --input ./minhash-grouped-copy-input.parquet \
  --output ./exact-signature-grouped --read-blocks 16 --object-store-mib 256 --pairs 3

python benchmarks/document_minhash/benchmark_ray_permutation.py \
  --before ../main-7994f38 --after ../exact-signature-cache \
  --input ./contamination-run/input.parquet --expected-export ./short-text-retained.jsonl \
  --output ./exact-signature-stable-uid --read-blocks 16 --union-find-actors 4 \
  --object-store-mib 256 --profile-cpu-batches --pairs 3
```

All inputs use character MinHash with 128 permutations, four Ray CPUs and four union-find actors. Wall time covers input, hashing, merge, filtering, export and Ray startup and shutdown. The public recipe assigns its own UIDs and exports Parquet. The low-repeat probe assigns UIDs by input row position and compares the ordered JSONL export against the earlier 33,305-record checksum.

| Workload | Median wall time | Median MinHash time | Input throughput | Median peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 100,914 rows, copies shuffled | 20.114 → 19.579 s | 10.478 → 10.092 s | 5,017 → 5,154 rows/s | 4,098 → 4,103 MiB |
| 100,914 rows, copies grouped by ID | 21.414 → 15.150 s | 12.233 → 6.207 s | 4,713 → 6,661 rows/s | 4,055 → 4,075 MiB |
| 35,189 original rows, fixed UIDs | 11.838 → 11.602 s | 4.607 → 4.468 s | 2,973 → 3,033 rows/s | 3,728 → 3,740 MiB |

Each recipe used three alternating pairs. The candidate was faster in all nine pairs. The grouped workload had the largest gain, 41.3% higher throughput, with paired wall-time gains of 6.20 to 6.34 s. The shuffled workload gained 2.7% and the original workload gained 2.0%. The original workload's median summed MinHash-worker CPU time was effectively flat at 8.297 and 8.328 s.

Both repeated workloads contain 67,608 rows after the first occurrence of their lowercase text. All twelve Parquet exports matched the earlier independent 33,306-record multiset. The grouped exports shared one read-order digest. The shuffled exports had five digests. The original input contains 342 repeat rows by the same exact-text count. All six fixed-UID exports matched the earlier ordered JSONL checksum byte for byte.

The initial automatic-UID pilot on the original input returned 33,305 records in both arms and selected 13 different representative IDs in each direction. Rerunning upstream at the same revision selected 58 different representative IDs in each direction. Common IDs retained identical records. These pilot sessions are excluded from the timing table. The fixed-UID control holds representative identity and order constant.

[Per-run measurements, output digests and the automatic-UID control](results-ray-minhash-exact-signature-cache.json)

### Combine the exact signature cache with columnar bands and checkpoint guards

Use integration baseline `290b3c8`, which combines #1297, #1299 and #1301, and candidate `23dcf5e`, which adds the cache from #1302. Run the same grouped and wide Parquet inputs prepared above. The grouped recipe uses 128 permutations. The wide recipe uses 64 bands of four rows each and 4 KiB attachments.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../checkpoint-band-columns --after ../cache-columnar-checkpoints \
  --input ./minhash-grouped-copy-input.parquet --output ./integrated-cache-grouped \
  --read-blocks 16 --object-store-mib 256 --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../checkpoint-band-columns --after ../cache-columnar-checkpoints \
  --input ./bts-wide-band-recipe/input.parquet --output ./integrated-cache-wide \
  --read-blocks 16 --band-layout 64 4 --object-store-mib 512 --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../checkpoint-band-columns --after ../cache-columnar-checkpoints \
  --output ./integrated-cache-fault
```

Use the same CPU and spill-probe environment as the earlier guarded band-column comparison.

| Workload | Median session | Median MinHash | Input throughput | Median peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 100,914 grouped rows | 22.755 → 16.086 s | 14.083 → 6.705 s | 4,435 → 6,273 rows/s | 3,999 → 4,025 MiB |
| 74,463 shuffled wide rows | 28.060 → 27.880 s | 14.013 → 13.933 s | 2,654 → 2,671 rows/s | 7,103 → 7,115 MiB |

Grouped throughput rose 41.5%, with all three alternating pairs faster by 5.95 to 7.23 s. The wide workload was effectively flat. Its two faster pairs gained 0.34 and 0.54 s, and the other took 0.41 s longer. Median wide spill moved from 630 to 607 MiB and restore from 328 to 331 MiB.

Each grouped export matched the earlier 33,306-record oracle, with one observed Parquet read order across all runs. Each wide export matched the earlier 24,489-record oracle, including its full attachments. There were four observed wide read orders across all six runs. In the injected-failure replay, both revisions reused the UIDs for the failed 1,024-row task and exported all 4,096 expected records from 16,384 inputs.

[Paired recipe measurements and fault results](results-ray-minhash-integrated-exact-cache.json)

### Replay committed UIDs after the upstream checkpoint merges

Upstream `48d5eae` includes the stable-UID snapshot reuse from #1292 and per-invocation checkpoints from #1299. Compare it with `cb7c495`, which merges that exact upstream revision into #1301 and retains the automatic-UID task replay changes. The chained recipe passes data through MinHash, whitespace normalization, and a second MinHash before exporting complete records.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../main-48d5eae --after ../retry-cb7c495 \
  --output ./merged-main-uid-retry

python benchmarks/document_minhash/benchmark_ray_minhash_checkpoints.py \
  --before ../main-48d5eae --after ../retry-cb7c495 \
  --output ./merged-main-chained --documents 8192 \
  --object-store-mib 256 --pairs 3
```

The runs use four CPU slots on Ray 2.52.0. The fault replay injects a retry after bands are submitted. The chained recipe checks both the complete-record output and removal of temporary checkpoint files by the executor.

On 16,384 inputs, upstream assigned new UIDs to the failed task's 1,024 rows and lost 256 of the expected 4,096 groups. #1301 reused all 1,024 UIDs and returned all 4,096 records. An initial candidate session hit a Windows Ray agent port collision before entering the operator. The reported fault comparison uses the fresh replay of both revisions.

All six chained sessions exported 8,192 complete records from 32,768 inputs and removed their checkpoint files. Across three alternating pairs, the full-session median was 14.944 s on upstream and 15.914 s with #1301 (+6.5% wall time).

The refreshed #1302 checkout `b39d173` was also checked against uncached CPU messages. Run the differential probe from that checkout with its dependencies installed.

```bash
python ../benchmark-checkout/benchmarks/document_minhash/verify_ray_minhash_exact_cache.py
```

The 25 cases compare exact band-key bytes and ordered UIDs per partition. They cover character, space and punctuation tokenization, both lowercase settings, ignore-pattern removal, and a budget small enough to fill. A separate oversized-text case exercises the default 4 MiB budget. It recomputes both oversized occurrences and reuses the signature for the smaller repeated text. Every case matched the uncached messages.

| Refreshed PR | Focused local tests | Selected tests on two Ray nodes on one host |
| --- | ---: | ---: |
| #1297, `4facc4a` | 22 | 3 |
| #1301, `cb7c495` | 23 | 4 |
| #1302, `b39d173` | 22 | 3 |

[Chained runs, fault replay and cache matrix](results-ray-minhash-upstream-refresh.json)

### Reuse committed CPU rows after hashing

Compare `cb7c495` with `bf9cd83`. Both write and read the per-invocation Parquet checkpoint before submitting any bands. The candidate keeps the full checkpoint rows from the CPU hash tasks in the Ray object store and feeds those rows to filtering. This trades the baseline's projected hash read and later full filtering read for one full read and materialization.

```bash
python benchmarks/document_minhash/benchmark_ray_minhash_checkpoints.py \
  --before ../retry-cb7c495 --after ../reuse-committed-rows \
  --output ./reuse-committed-chained --documents 8192 \
  --object-store-mib 256 --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-cb7c495 --after ../reuse-committed-rows \
  --input ./bts-wide-band-recipe/input.parquet --output ./reuse-committed-wide \
  --read-blocks 16 --band-layout 64 4 --object-store-mib 512 --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../retry-cb7c495 --after ../reuse-committed-rows \
  --output ./reuse-committed-fault
```

Use the same CPU and spill-probe environment as the earlier guarded band-column comparison. The wide table includes the original 4 KiB attachments, and the full-run spill and restore counters include all Ray stages. The filtering execution-plan comparison records whether a Parquet scan is scheduled alongside filtering.

| Dataset | Median full session | Median filter-plan elapsed | Median peak process-tree RSS | Median spilled / restored |
| --- | ---: | ---: | ---: | ---: |
| 32,768 rows, two chained MinHash stages | 15.137 → 14.954 s | 1.180 → 1.120 s | — | — |
| 74,463 wide rows, 64 bands | 31.286 → 33.653 s | 3.080 → 1.150 s | 6,966 → 9,163 MiB | 607 / 298 → 1,904 / 1,763 MiB |

Ray's filtering plans used cached input blocks in the candidate in every run. The chained row sums both plans that contain filtering, including the normalization and checkpoint write downstream of the first filter. In the wide recipe, median MinHash time rose from 17.332 to 21.312 s and all three full sessions took 1.84 to 2.87 s longer in their respective pairs. The extra object-store spill and restore outweighed the shorter filtering plan on this workload, so #1301 keeps the projected CPU read.

All six chained runs exported the same 8,192 records, and all six wide runs exported the same 24,489 complete records as a multiset. In the separate fault replay, both revisions reused the UIDs of the failed 1,024-row task and returned all 4,096 expected records. The candidate passed 23 focused tests locally.

[Execution plans, per-run timings and fault replay](results-ray-minhash-reuse-committed-records.json)

### Compare compression codecs for the CPU UID checkpoint

The baseline `cb7c495` uses the default Snappy codec. The candidate `7473901` writes the CPU UID checkpoint without compression. The recipe, checkpoint directory structure, 1,024-row group setting, UID assignment, projected read, and final export stay the same in both arms. The checkpoint probe captures temporary file sizes before cleanup.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-cb7c495 --after ../uncompressed-uid-checkpoint \
  --input ./bts-wide-band-recipe/input.parquet --output ./checkpoint-codec-wide \
  --read-blocks 16 --band-layout 64 4 --object-store-mib 512 \
  --checkpoint-stats --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-cb7c495 --after ../uncompressed-uid-checkpoint \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./checkpoint-codec-mixed \
  --read-blocks 16 --tokenization space --object-store-mib 512 \
  --checkpoint-stats --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../retry-cb7c495 --after ../uncompressed-uid-checkpoint \
  --output ./checkpoint-codec-fault
```

Use the CPU configuration and gRPC dependency from the earlier guarded band-column replay. Ray's logged write-plan time includes reading source data and assigning UIDs. The projected hash-plan time includes reading text and UID columns, computing MinHash, and submitting bands.

| Input | Median end-to-end time | Median assign-and-write plan | Median projected read-and-hash plan | Median checkpoint size |
| --- | ---: | ---: | ---: | ---: |
| 74,463 wide rows, 64 bands | 31.142 → 31.497 s | 2.610 → 2.600 s | 14.400 → 14.430 s | 293.9 → 300.7 MiB |
| 35,195 mixed-length rows | 16.046 → 15.548 s | 1.210 → 1.100 s | 5.280 → 5.320 s | 24.3 → 41.3 MiB |

The uncompressed setting changed end-to-end throughput by −1.1% on wide rows and +3.2% on mixed-length rows. The checkpoint grew by 2.3% and 70.1% respectively. Each wide run wrote 24 files and 80 row groups. Each mixed run wrote three files and 36 row groups. The projected hash-plan medians were close across arms. The mixed write plan was about 0.11 s faster without compression, but the checkpoint was 17.0 MiB larger. #1301 keeps the default codec.

All 12 complete exports matched their earlier checksums, with 24,489 wide records and 17,503 mixed records. Both injected failures replayed the same 1,024 UIDs and retained the 4,096-record oracle.

[Checkpoint sizes, stage timings and output checksums](results-ray-minhash-checkpoint-codec.json)


### Screen compressed CPU UID checkpoints and replay Zstandard

A single-file PyArrow screen writes each fixture with Snappy, LZ4, Zstandard level 1, and no compression. Each write is followed by a projected read of text and UID and a full record read. The reads run immediately after the write with the filesystem cache available. The probe rotates codec order across four repetitions and checks both read results against the Arrow input.

```bash
python benchmarks/document_minhash/benchmark_uid_checkpoint_codecs.py \
  --wide ./bts-wide-band-recipe/input.parquet \
  --mixed ./ray-word-mixed-fixture/space-mixed.parquet \
  --output ./uid-codec-screen
```

| Codec | Wide size | Wide write + reads | Mixed size | Mixed write + reads |
| --- | ---: | ---: | ---: | ---: |
| Snappy | 293.52 MiB | 0.42 s | 24.31 MiB | 0.18 s |
| LZ4 | 295.02 MiB | 0.44 s | 25.16 MiB | 0.18 s |
| Zstandard level 1 | 152.49 MiB | 0.58 s | 19.82 MiB | 0.22 s |
| Uncompressed | 300.31 MiB | 0.33 s | 41.34 MiB | 0.10 s |

The [Zstandard candidate](https://github.com/apex-mochen/data-juicer/commit/cc736017f3303afb8c53f1f64f987977a25905ad) changes the CPU UID checkpoint writer on top of `cb7c495`. It keeps the same projected CPU read, full filtering read, and 1,024-row group setting. Use the same four Ray CPU slots, spill-probe environment, and fixture hashes as in the previous comparison.

```bash
python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-cb7c495 --after ../zstd-uid-checkpoint \
  --input ./bts-wide-band-recipe/input.parquet --output ./zstd-checkpoint-wide \
  --read-blocks 16 --band-layout 64 4 --object-store-mib 512 \
  --checkpoint-stats --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_bts_recipe.py \
  --before ../retry-cb7c495 --after ../zstd-uid-checkpoint \
  --input ./ray-word-mixed-fixture/space-mixed.parquet --output ./zstd-checkpoint-mixed \
  --read-blocks 16 --tokenization space --object-store-mib 512 \
  --checkpoint-stats --spill-stats --pairs 3

python benchmarks/document_minhash/benchmark_ray_minhash_task_retry.py \
  --before ../retry-cb7c495 --after ../zstd-uid-checkpoint \
  --output ./zstd-checkpoint-fault
```

| Input | Median full session | Input throughput | Median checkpoint size | Median sampled peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 74,463 wide rows, 64 bands | 31.726 → 31.456 s | 2,347 → 2,367 rows/s | 293.93 → 152.78 MiB | 6,965 → 7,128 MiB |
| 35,195 mixed-length rows | 15.868 → 15.804 s | 2,218 → 2,227 rows/s | 24.31 → 19.82 MiB | 4,408 → 4,361 MiB |

Zstandard reduced temporary checkpoint bytes by 48.0% and 18.5%. The median throughput changed by +0.9% and +0.4%. Each recipe had one slower Zstandard session in its three pairs. The wide workload's median spill and restore moved from 633 and 290 MiB to 667 and 372 MiB. The mixed runs recorded no spill. #1301 retains Snappy as the default. Zstandard level 1 remains a measured option for workloads constrained by checkpoint disk space.

All 12 exports matched the earlier complete-record multiset checksums. The wide workload produced five observed Parquet read orders across six runs, and the mixed workload produced one. In the injected retry, both revisions reused all 1,024 UIDs and matched the 4,096-record oracle. The candidate passed 23 focused regression tests on Windows.

[Codec screen, paired Ray sessions, phase timings, and retry results](results-ray-minhash-zstd-checkpoint-codec.json)


### Replay native C++ MinHash with isolated runs

Compare upstream `48d5eae` with [`12ddb99`](https://github.com/apex-mochen/data-juicer/commit/12ddb99836523565b89d68eea3ff7531c3ae2d72). The public Ray recipe reads and exports Parquet. The single-stage arm runs C++ MinHash and then whitespace normalization. The chained arm runs the same stages and then a second C++ MinHash. Both use the same 32,768 input rows with four copies of each original. The oracle contains 8,192 full normalized records.

Build the repository's `minhash` and `tokenize` native extensions for your Python and make them importable from both tested checkouts. Install the standard Ray recipe dependencies and `bitarray`. These runs used Windows 11, Python 3.12.14, Ray 2.52.0, PyArrow 26.0.1, and the same MinGW-w64/OpenMP binaries in both checkouts. Each recipe session used eight Ray CPU slots, two union-find actors, and a 256 MiB object store.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../cpp-minhash-isolated-runs \
  --output ./cpp-minhash-isolation --documents 8192 --pairs 3 --cpus 8
```

| Recipe | Upstream | Isolated runs |
| --- | --- | --- |
| Single MinHash, median wall time | 12.069 s, 2,715 input rows/s | 12.356 s, 2,652 input rows/s |
| Chained MinHash, successful exports | 0/3 (duplicate actor name) | 3/3 (14.658 s, median) |

All nine successful sessions matched the checksum of the full-record oracle and cleaned up their Parquet checkpoints. The single-stage MinHash phase medians were 1.944 s and 1.899 s, while end-to-end time increased 2.4%. The wall clock includes Ray startup, the public executor, export, and shutdown. The candidate also passed the native multi-threaded kernel test and the repeated-invocation regression on one Ray node and on two Ray nodes on the same host.

An exploratory implementation used an adaptive hash actor pool. Two chained sessions completed. In the third, the Windows Raylet aborted while serializing an invalid UTF-8 byte in a worker exit detail. The reported comparison uses the fixed-size hash actor pool. The data records the exploratory failure separately from the final pairs.

[Complete-record checksums, timings, and native test results](results-ray-cpp-minhash-run-isolation.json)


### Replay committed UIDs after a native hash task retry

The run-isolation head `12ddb99` submits bands with UIDs assigned in the same Ray actor task. A retry after submission can allocate new UIDs while the original bands remain in the union-find input. The [follow-up](https://github.com/apex-mochen/data-juicer/commit/656dd778b83e6e2248cb159e575aca95efc405c4) changes the checkpoint order. It commits UIDs before submitting any bands, reads only text and UID for native hashing, and accepts noncontiguous UIDs in the C++ batch kernel. The scalar start-UID call remains covered by the native tests.

Run the fault script from each checkout with the corresponding native extension built. It uses the same Parquet fixture and fails the same 1,024-row text batch after its first band submission. The full export is compared with the exact-copy oracle.

```bash
# From the run-isolation checkout
python ../benchmarks-checkout/benchmarks/document_minhash/replay_ray_cpp_minhash_task_retry.py ./retry-base --expect loss

# From the committed-UID checkout
python ../benchmarks-checkout/benchmarks/document_minhash/replay_ray_cpp_minhash_task_retry.py ./retry-committed --expect preserve
```

| 16,384 input rows | Run isolation | Committed UIDs |
| --- | ---: | ---: |
| Failed batch UID range before retry | 0–1,023 | 0–1,023 |
| Replayed batch UID range | 1,024–2,047 | 0–1,023 |
| Retained full records | 3,840 | 4,096 |
| Missing expected records | 256 | 0 |

For the no-fault comparisons, run the public recipe benchmark with the isolated runs checkout as `--before` and the committed-UID checkout as `--after`. The second command adds a deterministic 4 KiB attachment to each unique record.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../cpp-minhash-isolated-runs --after ../cpp-minhash-committed-uids \
  --output ./cpp-minhash-uid-replay --documents 8192 --pairs 3 --cpus 8

python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../cpp-minhash-isolated-runs --after ../cpp-minhash-committed-uids \
  --output ./cpp-minhash-uid-replay-wide --documents 8192 --pairs 3 --cpus 8 \
  --attachment-bytes 4096 --standalone-only
```

| 32,768-row recipe | Run isolation median | Committed UIDs median |
| --- | ---: | ---: |
| One stage, text | 12.397 s | 11.875 s |
| Two stages, text | 14.834 s | 14.808 s |
| One stage, 4 KiB attachments | 14.458 s | 14.868 s |

All 18 sessions matched their full-record oracle and removed the checkpoint files after export. Both arms used the same one-node, eight-CPU Ray configuration. The observed differences varied across pairs. Four focused native tests passed on one node and on two Ray nodes on the same Windows host. The test-only updates after the benchmarks leave the operator and native kernel identical to the timed revisions.

[Matched retry, paired timings, and checksums](results-ray-cpp-minhash-committed-uids.json)


### Filter native MinHash by UID across reordered checkpoint rows

The native filter previously packed each consecutive bucket run and applied the returned bitmap bits in input order. Bitmap selection emits the bits in slot order. The mismatch can drop the wrong records when Ray delivers an out-of-order batch. The [candidate](https://github.com/apex-mochen/data-juicer/commit/1a0fdf3bfef8f3ee8fe3fed287633600250638aa) requests duplicate bitmaps once per touched union-find partition and checks each row's own UID bit. A stored 2,048-slot duplicate bitmap uses 256 bytes of payload.

These comparisons use the public Ray executor with the Windows native extensions, eight Ray CPU slots, two union-find partitions, a 256 MiB object store, and 32,768 inputs. Use the upstream `48d5eae` checkout and the candidate checkout.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../native-bitmap-filter \
  --output ./native-bitmap-wide --documents 8192 --pairs 3 --cpus 8 \
  --attachment-bytes 4096 --standalone-only

python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../native-bitmap-filter \
  --output ./native-bitmap-shuffled --documents 8192 --pairs 3 --cpus 8 \
  --shuffle-checkpoint-rows --standalone-only
```

The wide recipe carries a 4 KiB attachment per record. Across all three pairs, wall time dropped by 0.66–0.69 s. The median fell from 13.504 to 12.848 s and input throughput rose from 2,427 to 2,551 rows/s (+5.1%). The logged plan that includes the checkpoint scan, MinHash filter, and normalization moved from 3.41 to 3.06 s. All six exports matched the complete-record oracle.

The second recipe deliberately permutes rows within each checkpoint read batch. Each upstream run still exported 8,192 rows. It lost 2,445–2,471 distinct expected records and exported the same number of extra duplicate rows. All three candidate exports matched the full oracle. Use this replay to check correctness under a controlled block layout. Its timings are included in the raw data.

For a filter-only comparison, run the same probe from each native checkout. It sends actual Ray RPCs to four union-find actors, checks output order, and measures five warm calls on each 8,192-row batch.

```bash
python ../benchmarks-checkout/benchmarks/document_minhash/benchmark_native_minhash_filter_rpc.py ./bitmap-rpc.json
```

| Filter batch | Actor resolutions per call | Median filter call |
| --- | ---: | ---: |
| 4 buckets, 2,048 rows per bucket | 4 → 4 | 1.90 → 1.28 ms |
| 256 buckets, 32 rows per bucket | 256 → 4 | 64.03 → 1.52 ms |

The focused tests passed on one Ray node and two Ray nodes on the same Windows host. The regression covers irregular bucket order, sparse slots, large integer UIDs, the empty table schema, and the number of actor resolutions.

[Paired recipes, correctness counts, and RPC samples](results-ray-cpp-minhash-ordered-filter.json)


### Verify native MinHash run isolation, retry, and filtering together

The integration checkout combines run isolation from #1303, the committed-UID follow-up, and the packed partition bitmaps from #1304. The filter uses the union-find handles belonging to its run. The two independent PRs overlap in the filter implementation and tests. [Integration commit](https://github.com/apex-mochen/data-juicer/commit/01e43ba5f1db14c730c1718bd0be4fac54cbb52f)

The fault fixture contains 2,048 distinct documents. Each uses two whitespace variants with two copies per variant. The first native MinHash stage retains 4,096 variants. Data-Juicer's whitespace mapper makes the variants identical within each document, so the final exact-copy oracle has 2,048 records. The harness retries the same 1,024-row hash batch after its bands are sent, permutes rows at the second checkpoint read, and exports the first stage again after the second stage finishes.

Run each command from its own checkout with that revision's native extensions built.

```bash
# Run isolation, 12ddb99
python ../benchmarks-checkout/benchmarks/document_minhash/replay_native_minhash_integrated.py ./native-legacy --expect legacy

# Run isolation plus committed UIDs, 656dd77
python ../benchmarks-checkout/benchmarks/document_minhash/replay_native_minhash_integrated.py ./native-committed --expect uid_only

# Integrated code, 01e43ba
python ../benchmarks-checkout/benchmarks/document_minhash/replay_native_minhash_integrated.py ./native-combined --expect integrated
```

| Code under test | Reused all 1,024 UIDs | Late first-stage export | Second-stage export | Missing final records |
| --- | --- | ---: | ---: | ---: |
| Run isolation | No | 4,096 correct | 1,536 | 884 |
| Run isolation and committed UIDs | Yes | 4,096 correct | 2,048 | 496 |
| All three changes | Yes | 4,096 correct | 2,048 correct | 0 |

In the public Ray recipe benchmark, all twelve no-fault runs read the same 32,768 wide records and exported all 8,192 expected complete records. The wall clock includes Ray startup and shutdown. Use `--before` with the run-isolation checkout for the first comparison and the committed-UID checkout for the second.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../cpp-minhash-isolated-runs --after ../native-minhash-integrated \
  --output ./native-integration-wide --documents 8192 --pairs 3 --cpus 8 \
  --attachment-bytes 4096 --chained-only

python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../cpp-minhash-committed-uids --after ../native-minhash-integrated \
  --output ./native-integration-bitmap --documents 8192 --pairs 3 --cpus 8 \
  --attachment-bytes 4096 --chained-only
```

| Comparison | Baseline median | Integrated median | Paired wall-time changes |
| --- | ---: | ---: | --- |
| Add committed UIDs and packed bitmaps to #1303 | 16.754 s | 17.472 s | +0.903, +1.087, +0.718 s |
| Add packed bitmaps with committed UIDs in both arms | 17.551 s | 17.775 s | +1.341, −0.051, −2.354 s |

The combined changes increased median full-session wall time by 4.3% relative to #1303 in the first comparison. With committed UIDs in both arms, adding the bitmap filter produced changes in both directions across the pairs. The integrated branch passed five native tests on one Ray node and five on two Ray nodes on the same Windows host.

[Fault counts, input checksums, phase timings, and paired results](results-ray-cpp-minhash-integrated.json)


### Verify native MinHash shingle boundaries and normalization

The native token window now includes the final complete window and separates adjacent word tokens. The calculator applies the configured lowercase and ignore pattern before tokenization, and encodes SentencePiece pieces as UTF-8. The character path encodes each Unicode window directly. [Candidate commit](https://github.com/apex-mochen/data-juicer/commit/e0997937ae2607a09db333800e2b9aa4be401c15)

Build the native extensions in both checkouts. The script trains a small SentencePiece word model from synthetic text for the fourth case. Install SentencePiece in the environment used to run the recipes.

```bash
python benchmarks/document_minhash/replay_native_minhash_shingle_boundaries.py \
  --before ../data-juicer-main --after ../native-complete-shingles \
  --output ./native-shingle-boundaries
```

| Public Ray recipe | Old output | Fixed output |
| --- | ---: | ---: |
| Character, 1,024 distinct exact-width groups | 1 retained | 1,024 retained |
| Character, 1,024 groups that differ in the final window | 512 retained | 1,024 retained |
| Space, four expected groups | Four rows with one missing group | Four correct groups |
| Punctuation, four expected groups | Four rows with one missing group | Four correct groups |
| SentencePiece, three expected groups | Type error when joining pieces | Three correct groups |

The character fixture contains 8,192 rows. The space and punctuation recipes check both ambiguous token boundaries and equivalent text after applying the configured normalization. The validation checks the retained representative of every expected group.

Run the paired character recipe on 32,768 rows with 4 KiB attachments.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../native-complete-shingles \
  --output ./native-shingle-wide --documents 8192 --pairs 3 --cpus 8 \
  --attachment-bytes 4096 --standalone-only
```

All six wide exports matched the complete-record oracle. Median full-session time was 13.185 to 12.903 s, or 2,485 to 2,540 input rows/s. The paired changes in wall time were −0.087, −0.702, and +0.150 s. The logged MinHash stage, which includes the checkpoint write, improved from 2.714 to 2.324 s at the median, with all three pairs faster. The wide matrix timed `30bfe21`. The final follow-up handles empty ignore patterns. This recipe uses the default unset pattern.

A separate local probe checks exact equality of the inclusive shingle sets before timing the two character paths. On 8,192 inputs per workload, the median was 60.7 to 31.8 ms for ASCII and 63.2 to 31.9 ms for multilingual text. Run it from the fixed checkout.

```bash
python ../benchmarks-checkout/benchmarks/document_minhash/benchmark_native_character_shingles.py ./native-shingle-kernel.json
```

[Boundary results, paired recipe measurements, and equal-shingle-set timings](results-ray-cpp-minhash-complete-shingles.json)

### Hash repeated native MinHash texts once per batch

The native Ray MinHash calculator hashes each distinct input text once per Arrow batch. Other rows with that exact text contribute a direct link to the first row's UID. The reducer merges those links with the shared-band connections. This preserves the connected components and the minimum-UID representative of each component. [Candidate commit](https://github.com/apex-mochen/data-juicer/commit/2fae67ceec7295959f3466db964205bb1bca60c3)

Build the native extensions in both checkouts. The public Ray recipe benchmarks below use generated Parquet data, eight local Ray CPU slots, and three alternating baseline/candidate pairs per workload. Wall time includes startup, reading, hashing, merging, checkpointing, export, and shutdown.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../native-exact-text-batches \
  --output ./native-batch-hot --documents 2048 --copies 8 --hot-copies 8192 \
  --bands 64 --pairs 3 --cpus 8 --standalone-only

python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../data-juicer-main --after ../native-exact-text-batches \
  --output ./native-batch-unique --documents 8192 --copies 1 --bands 8 \
  --pairs 3 --cpus 8 --attachment-bytes 4096 --standalone-only
```

| Workload | Median full session | Input rows/s | Median MinHash stage | Median reducer merge | Submitted band pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24,576 rows, 2,048 distinct texts, 64 bands | 11.653 → 10.531 s | 2,109 → 2,334 | 2.617 → 1.721 s | 0.865 → 0.359 s | 1,572,864 → 131,328 |
| 8,192 unique texts, 4 KiB attachments, 8 bands | 11.267 → 11.117 s | 727 → 737 | 1.853 → 1.905 s | 0.149 → 0.130 s | 65,536 → 65,536 |

The high-repeat recipe submitted 22,524 direct links alongside the remaining band pairs. End-to-end throughput rose by 10.7% at the median, with paired wall-time changes of −1.841, −0.943, and −1.122 s. The unique-text pairs changed by −0.393, +0.238, and −0.189 s, with variation in both directions. Every run matched its complete-record oracle. Three native regression tests passed on a single Ray node and on two Ray nodes on the same host.

The separate calculator probe captures the submitted arguments after native hashing and measures their protocol-5 pickle sizes. With 4,096 rows and 64 bands, the repeated-text arguments went from 7,849,549 to 1,009,443 bytes (87.1% smaller). The unique-text arguments went from 7,849,549 to 7,849,551 bytes. The probe measures serialized arguments locally. It does not measure Ray network traffic or process memory.

```bash
# Run separately from the baseline and candidate code checkouts.
python ../benchmarks-checkout/benchmarks/document_minhash/benchmark_native_minhash_exact_text_payload.py ./payload.json
```

[Input checksums, per-run timings, complete-record validation, and serialized argument counts](results-ray-cpp-minhash-exact-text-batches.json)

### Measure batch-local reuse on FineWeb

This follow-up to [Data-Juicer #1306](https://github.com/datajuicer/data-juicer/pull/1306) uses documents streamed from a pinned [FineWeb shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT). It selects the first 6,144 distinct nonblank texts with at least 128 characters after trimming. Each recipe reads 8,192 records. Exact copies of the original records are placed deliberately to control repeat rate and layout. The 75%-repeat inputs have the same record multiset. One places four copies of each source next to one another, and the other separates them with 2,047 other records.

The public Ray recipe uses 32 bands with four rows per band, two reducer partitions, and eight CPU slots on a single host. Each workload has three alternating baseline/candidate pairs. Wall time includes startup, read, MinHash, checkpointing, export, and shutdown.

| Exact repeats and input layout | Median full session | Input rows/s | Throughput change | Band pairs |
| --- | ---: | ---: | ---: | ---: |
| 25% adjacent | 12.991 → 12.383 s | 631 → 662 | +4.9% | 262,144 → 196,704 |
| 75% adjacent | 12.357 → 10.581 s | 663 → 774 | +16.8% | 262,144 → 65,792 |
| 75% separated | 11.955 → 12.104 s | 685 → 677 | −1.2% | 262,144 → 262,144 |

All six adjacent-copy pairs ran faster. Two of the three separated-copy pairs ran slower. Duplicate placement determines how many copies land inside the same hashing batch and can share its signatures.

The verification script calls the baseline native hasher and reconstructs its band-connected components using a separate local union-find. All 18 exports kept exactly one known record per matching component, with zero missing components or extra representatives. Repeated sessions in both arms could choose different source IDs within a near-duplicate component. The report records complete export hashes and the number of components whose representatives varied within each arm. The native regression tests exercise the minimum-UID choice with fixed UIDs.

Build the native extensions in both code checkouts. Run the first command from the benchmark checkout. If the local source snapshot is absent, the script streams its selected records from the pinned shard before timing starts. Run the second command from the baseline code checkout.

```bash
python benchmarks/document_minhash/benchmark_native_minhash_duplicate_placement.py \
  --before ../data-juicer-main --after ../native-exact-text-batches \
  --input ./fineweb-minhash-sample.parquet --output ./fineweb-placement \
  --cpus 8 --pairs 3

python ../benchmarks-checkout/benchmarks/document_minhash/verify_native_minhash_duplicate_placement.py \
  ../benchmarks-checkout/fineweb-placement/benchmark.json \
  ../benchmarks-checkout/fineweb-placement/group-verification.json
```

[Per-run data, input fingerprints, and component audit](results-ray-cpp-minhash-fineweb-placement.json)

### Verify the combined native MinHash changes

The fork's [integration branch](https://github.com/apex-mochen/data-juicer/tree/69899f1f126d769b777bff6c4d2292a2ea28fe48) combines run isolation, checkpoint UID replay, partition bitmaps, normalized shingle generation, and batch-local exact-text reuse. Both arms use the same native code build, checkpoint UID replay, and ordered bitmap filtering. The control includes the shingle fixes at commit `0c0521c`. The candidate additionally submits band keys once per exact text in each batch and passes the actual committed anchor UIDs to the native hasher.

Run the existing fault replay from each code checkout with native extensions built. It feeds 8,192 rows into the first MinHash stage, normalizes the 4,096 remaining variants, retries a 1,024-row batch after sending the second stage's bands, and permutes the second checkpoint rows before filtering. Export the first stage again after the second completes.

```bash
# From the control checkout at 0c0521c
python ../benchmarks-checkout/benchmarks/document_minhash/replay_native_minhash_integrated.py \
  ./native-review-fault-control --expect integrated

# From the candidate checkout at 69899f1
python ../benchmarks-checkout/benchmarks/document_minhash/replay_native_minhash_integrated.py \
  ./native-review-fault-candidate --expect integrated
```

Both arms reused all 1,024 UIDs on retry, exported the expected 4,096 first-stage records and 2,048 final records, and cleaned the temporary checkpoints. The second-stage band-pair count, including replay, went from 40,960 to 20,480. The candidate passed nine native tests on one Ray node and on two Ray nodes on the same Windows host.

The public two-stage Ray recipe uses 24,576 generated records with 4 KiB attachments and 64 bands. Three alternating baseline/candidate pairs use eight local Ray CPU slots and a 256 MiB object store. Full-session time includes startup, reading, both MinHash stages, checkpointing, export, and shutdown.

```bash
python benchmarks/document_minhash/benchmark_ray_cpp_minhash_isolation.py \
  --before ../native-review-control --after ../native-review-integration \
  --output ./native-review-rich --documents 2048 --copies 8 --hot-copies 8192 \
  --bands 64 --attachment-bytes 4096 --pairs 3 --cpus 8 --chained-only
```

| Metric | Control | Candidate |
| --- | ---: | ---: |
| Median full-session time | 18.543 s | 15.674 s |
| Median input rows/s | 1,325 | 1,568 |
| Median first-stage band pairs | 1,572,864 | 131,584 |
| Median second-stage band pairs | 131,072 | 131,072 |

Median throughput rose by 18.3%. Paired wall-time changes were −2.869, −2.969, and −2.045 s. All six runs exported the same 2,048 complete records. One earlier control attempt stopped in the Windows Ray object-store startup check before executing the recipe. The recorded timing matrix used fresh sessions after that failure.

[Per-run timings, input digests, and retry audit](results-ray-cpp-minhash-review-integration.json)

### Run the focused native MinHash checks on Ubuntu

[The Ubuntu workflow source](native-minhash-linux.yml) builds both extensions from source, runs the nine native tests on one Ray node and on two nodes on the same host, then replays the committed batch and reorders the second checkpoint. It uses GitHub-hosted Ubuntu 24.04, Python 3.12, Ray 2.52.0, and PyArrow 26.0.1. The test checks the number of live Ray nodes before running each suite.

The fork's [Linux validation branch](https://github.com/apex-mochen/data-juicer/tree/bench/native-minhash-linux) starts at the verified integration commit. To trigger the job, place the workflow at `.github/workflows/native-minhash-linux.yml` on that branch. The job uses read-only repository access and fetches the replay script from the pinned benchmark revision. The existing upstream `Testing` workflow remains separately gated.

### Keep decoded text bounded during batch hashing

The original [exact-text PR head](https://github.com/apex-mochen/data-juicer/commit/ccd2ee82cac7e587f87891ca49ff7faa2ccbd38d) materializes all texts in each Arrow batch before shingling. Two probes store row offsets by Python text hash and check the original text for equality before linking UIDs. The [row-by-row variant](https://github.com/apex-mochen/data-juicer/commit/5cd489a902da25f7eb7ce02bebd097ed2424cd90) decodes one scalar at a time. The [64-row variant](https://github.com/apex-mochen/data-juicer/commit/b00ecbcdff50e3f094a2dc37a506f815c7dcdcce) decodes a small Arrow slice at a time and compares candidate copies inside the decoded slice when possible. Both leave the complete Arrow input and native shingle workspaces in place.

The calculator probe uses FineWeb documents extended by repeating their own text to exercise long rows, with median UTF-8 lengths of about 60 KiB and 55 KiB in the two fixtures. It runs real native hashing in a separate Windows Python process and captures the arguments passed to a mocked Ray actor. Sampled RSS is reported as the peak during the call minus the process working set immediately before the call. The values below are medians of three runs. All runs matched the upstream anchor-band digest. On the adjacent-copy input both variants submitted 1,280 band pairs and 480 links, matching the original PR head.

| Calculator workload | Upstream peak RSS increase (MiB) | Original PR head (MiB) | Row-by-row (MiB) | 64-row blocks (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 640 unique long texts | 187.5 | 195.8 | 187.4 | 187.8 |
| 640 rows, 160 long texts with adjacent copies | 374.3 | 95.5 | 95.4 | 95.5 |

For the public recipe comparison, each layout uses the same 8,192 unextended FineWeb records as the earlier placement experiment. Each candidate has three fresh A/B pairs using the original PR head as its control. Full-session time includes Ray startup, Parquet input and export, hashing, checkpointing, and shutdown.

| FineWeb layout | Row-by-row throughput change | 64-row throughput change | 64-row median full session |
| --- | ---: | ---: | ---: |
| 25% adjacent copies | -2.9% | +0.4% | 12.423 → 12.370 s |
| 75% adjacent copies | -0.1% | -0.3% | 10.359 → 10.392 s |
| 75% separated copies | +0.1% | -1.0% | 11.700 → 11.817 s |

All 36 exports kept exactly one source record per independently reconstructed native band component, with zero missing or extra representatives. The tests force equal fingerprints for distinct texts and place duplicate rows across Arrow chunks and decoding slices. Each variant passed three native tests on one Ray node and on two Ray nodes on the same Windows host. The PR follow-up uses the 64-row variant.

Build the native extensions in each checkout. Prepare the pinned FineWeb source snapshot with the earlier duplicate-placement benchmark. Then run either variant with the calculator probe and the same public recipe. Use the directories for upstream `48d5eae`, original PR head `ccd2ee8`, and one of the two decoding candidates.

```bash
python benchmarks/document_minhash/benchmark_native_minhash_long_rss.py \
  --input ./fineweb-minhash-sample.parquet --output ./native-minhash-decode-rss \
  --upstream ../data-juicer-main --current ../native-minhash-pr --candidate ../native-minhash-block \
  --deps ./native-dll-loader --pairs 3

python benchmarks/document_minhash/benchmark_native_minhash_duplicate_placement.py \
  --input ./fineweb-minhash-sample.parquet --output ./native-minhash-decode-placement \
  --before ../native-minhash-pr --after ../native-minhash-block --cpus 8 --pairs 3
```

Run the earlier placement verifier from upstream `48d5eae` on the resulting `benchmark.json` to check connected components.

[Row-by-row results](results-ray-cpp-minhash-bounded-text.json) · [64-row results](results-ray-cpp-minhash-block-decode.json)

### Batch duplicate trace reads in standalone MinHash

This benchmark follows the tracing configuration in [Data-Juicer #879](https://github.com/datajuicer/data-juicer/issues/879) and the discussion in [#1221](https://github.com/datajuicer/data-juicer/pull/1221). It uses character windows of 10, 128 permutations, Jaccard threshold 0.7, and a trace budget of 10¹² groups. The executor runs four workers with caches disabled, on one Windows host. The input comes from the same pinned QQP, GSM8K, and Chinese PAWS-X corpus used above. The runner takes the first 16,384 distinct texts after the seeded shuffle. It either places four adjacent copies of each record or keeps one copy.

The benchmark uses three alternating A/B pairs for each workload. Full-session time includes startup, reads, hashing, clustering, trace selection and export, result export, and shutdown. The sampling and selection interval starts after the last band has been merged and ends when the operator logs its retained count.

| Workload | Full-session wall time | Throughput | Collision scan | Trace sampling and selection |
| --- | ---: | ---: | ---: | ---: |
| 65,536 rows, four copies per source | 17.030 → 16.211 s | 3,848 → 4,043 rows/s | 0.943 → 0.939 s | 1.367 → 0.413 s |
| 16,384 rows, one copy per source | 7.884 → 7.937 s | 2,078 → 2,064 rows/s | 0.093 → 0.095 s | 0.052 → 0.039 s |

On the repeated workload, all three full sessions ran faster and the median throughput rose 5.1%. Each result contained 16,004 retained rows and 16,004 written duplicate pairs. With one copy per source, the 324 written near-duplicate pairs represented a much smaller part of the job, and median full-session throughput fell 0.7%. The retained JSONL and duplicate trace JSONL matched byte for byte in every comparison. The eight-worker pilot stopped during Windows multiprocessing before producing results. The paired matrix used four workers in both arms.

The candidate gathers logical row positions before reading them in batches of up to 256. Nested fields, group order, trace limits, and the UID operator's first-pair behavior are covered by the tests. Datasets with a custom format retain scalar reads.

Use the upstream [control](https://github.com/datajuicer/data-juicer/commit/dbff2b3bea7a96c33ab2de163f89c269deab060b) and [candidate](https://github.com/apex-mochen/data-juicer/commit/ebfa20fa283a093158f324fcd9c24738c4db7a78) checkouts. Use the raw sources linked under [Prepare inputs](#prepare-inputs). The measured runs used Python 3.12.14 and set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to 1.

```bash
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py \
  --before ../data-juicer-main --after ../standalone-trace-batched \
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet \
  --output ./standalone-trace-four-copies --documents 16384 --copies 4 --workers 4 --pairs 3
```

Use `--copies 1 --output ./standalone-trace-one-copy` for the companion workload.

[Per-run measurements and source fingerprints](results-standalone-minhash-trace.json)

### Reuse the UID scan for trace selection and survivor filtering

This experiment extends the single-column survivor path from [Data-Juicer #1238](https://github.com/datajuicer/data-juicer/pull/1238). The [original #1309 head](https://github.com/apex-mochen/data-juicer/commit/ebfa20fa283a093158f324fcd9c24738c4db7a78) batches duplicate record reads. Under UID tracing it scans the UID column to make a row map, indexes it once per input row to pick trace groups, and scans it again to select survivors. In the measured Hugging Face dataset path, each scalar lookup constructs a projected view of the UID column.

The [candidate](https://github.com/apex-mochen/data-juicer/commit/7bde1d7ea73cf3e0422d329461e04e461222d038) shares one batched UID scan between trace planning and survivor selection. It records each sampled group's first duplicate and maps the group's minimum UID to its input row. It resolves trace rows after scanning, so it can sample a group before its representative appears.

Both fixtures use four adjacent copies per source from QQP, GSM8K, and Chinese PAWS-X. They assign unique descending, sparse 64-bit UIDs above 2⁶². Both arms use four workers, character shingles with window size 10, 128 permutations, threshold 0.7, disabled caches, and tracing. Full-session time includes startup, hashing, clustering, trace materialization, and JSONL export.

For **196,608 rows**, the control was stopped after **975 s**. A stack snapshot showed it still performing a scalar UID lookup at zero-based row index **3,941** after clustering. The candidate read the exact same input and completed in **55.543 s**, with **5.598 s** spent on trace sampling and survivor selection. The control time is a lower bound from a stopped run. The candidate exported **46,174** rows in input order, and every traced representative had a smaller UID than its paired duplicate.

The **8,192-row** workload completed three alternating A/B pairs. Its exported datasets and trace files matched byte for byte.

| Metric | Original #1309 head | One UID scan |
| --- | ---: | ---: |
| Median full-session time | 78.514 s | 6.961 s |
| Median input throughput | 104 rows/s | 1,177 rows/s |
| Median collision scan | 0.076 s | 0.074 s |
| Median trace sampling and survivor selection | 70.961 s | 0.047 s |

The paired throughput change was +1027.8% at the median, with wall-time changes of -73.472, -71.553, -69.286 s. The UID audit confirmed 2,043 trace pairs with smaller representative UIDs. Fourteen standalone MinHash tests passed.

```bash
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py \
  --before ../standalone-trace-batched --after ../standalone-trace-uid-scan \
  --qqp qqp-validation.parquet --gsm8k train.jsonl --paws-x paws-x-zh-train.parquet \
  --output ./standalone-uid-trace --with-uid --documents 2048 --copies 4 --workers 4 --pairs 3
```

Use the candidate checkout as `--before` and omit `--after` for the single-arm 196,608-row reproduction, with `--documents 49152 --pairs 1` and a fresh output directory. Use the pinned inputs in [Prepare inputs](#prepare-inputs) and set thread counts as in the preceding benchmark. [Measurements, baseline cutoff, and UID audits](results-standalone-minhash-uid-scan.json)

### Combine batched signatures and duplicate tracing

The control is the [#1309 head](https://github.com/apex-mochen/data-juicer/commit/7bde1d7ea73cf3e0422d329461e04e461222d038). The [integration checkout](https://github.com/apex-mochen/data-juicer/commit/641edff1fcc7c3ea5601b6a8e5e06080a4c98a0d) adds the [#1283 head](https://github.com/apex-mochen/data-juicer/commit/3873de7455fec21f702ce61712cb9aeac3563e50) to that same trace implementation. This compares the incremental effect of batched signature mapping when trace reads and the UID scan are already batched.

Use the corpus from [Prepare inputs](#prepare-inputs) as `multilingual.parquet`. The measurements used Python 3.12.14, PyArrow 26.0.1, Hugging Face Datasets 4.8.4, and two CPU workers on Windows. Both arms ran the public CLI with tracing enabled and Data-Juicer caches disabled. The timer includes process startup, loading, hashing, clustering, both exports, and shutdown. Peak RSS sums the working sets of the CLI and its descendants sampled every 50 ms.

| Input | Median full-session time | Median input throughput | Median peak RSS | Retained / trace rows |
| --- | ---: | ---: | ---: | ---: |
| 196,608 rows, four adjacent copies and sparse descending UIDs | 74.246 → 13.368 s | 2,648 → 14,707 rows/s | 3,037 → 963 MiB | 46,174 / 46,174 |
| 49,152 rows, one copy without UIDs | 18.207 → 10.574 s | 2,700 → 4,648 rows/s | 1,387 → 912 MiB | 46,174 / 2,158 |

Each workload ran three alternating A/B pairs. Within each workload, both exports matched byte for byte across all six runs. The output audit checked retained input order, trace membership, and minimum UID behavior on the repeated input. Twenty-seven targeted tests passed on the integration checkout. Two earlier four-worker control runs failed during hashing. The first reported a full temporary drive. After moving temporary files, the second reported an unexpected worker exit. The timing table uses only the complete two-worker runs.

On the repeated input, the median processing time before clustering was 50.914 → 6.584 s. Collision scanning was 11.458 → 1.358 s and trace sampling and survivor selection took 5.451 → 0.617 s. The clustering algorithm and trace code were identical in both arms. The layout probe measured one Arrow chunk per row with scalar mapping and one per 128 rows with batch mapping, with identical values and logical buffer sizes. Repacking 65,536 precomputed rows into 512 chunks reduced median `process()` time from 1.697 to 0.626 s. The probe isolates a contribution from Arrow fragmentation. It uses a smaller in-memory dataset to control the layout, so its timing does not allocate the entire on-disk CLI gain to that factor.

```powershell
$env:TEMP = (New-Item -ItemType Directory -Force ./minhash-tmp).FullName
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-trace-uid-scan --after ../standalone-hash-and-trace `
  --source ./multilingual.parquet --output ./standalone-combined-uid `
  --with-uid --documents 49152 --copies 4 --workers 2 --pairs 3
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-trace-uid-scan --after ../standalone-hash-and-trace `
  --source ./multilingual.parquet --output ./standalone-combined-one-copy `
  --documents 49152 --copies 1 --workers 2 --pairs 3
```

Run the layout probe with the integration checkout on `PYTHONPATH`. It first compares the Arrow tables produced by both mapping paths. It then feeds the same precomputed values to `process()` in one-row and 128-row Arrow chunks. Repacking happens before timing, and each run checks the retained rows and trace UID order.

```powershell
$env:PYTHONPATH = (Resolve-Path ../standalone-hash-and-trace).Path
python benchmarks/document_minhash/probe_standalone_minhash_arrow_layout.py `
  --input ./standalone-combined-uid/input.parquet --output ./standalone-layout.json --rows 65536
```

[Per-run timings, input digests, and output audit](results-standalone-minhash-hash-and-trace.json)

### Release standalone MinHash band tables between operators

The [standalone patch](https://github.com/apex-mochen/data-juicer/commit/48b523e2225164e45a4b7a9d625362fec42bdae9) keeps the band tables inside the collision scan. The executor can retain both operator instances for the lifetime of a recipe, so the first pass's tables are otherwise still alive during the second pass. The shared scan now counts final roots among collision participants. Intermediate parents from transitive merges used to inflate the reported duplicate cluster count.

The chain runs standard document MinHash on `text`, then UID MinHash on the final text segment after the last newline. It uses the first 65,536 rows of the pinned multilingual corpus, two workers, caching disabled, and a trace budget of sixteen groups per operator. Both traces and the retained dataset are exported. The CLI stopwatch includes startup and shutdown. The sampler sums resident and private memory across the process tree about every 50 ms. The second hash phase is the interval from the first retained-row log to the second collision-scan start.

| Metric | Batched hash and trace control | Band tables released after each scan |
| --- | ---: | ---: |
| Median full-session wall time | 30.165 s | 30.431 s |
| Median input throughput | 2,173 rows/s | 2,154 rows/s |
| Median peak RSS | 1,841.1 MiB | 1,731.0 MiB |
| Median peak private memory | 1,347.1 MiB | 1,252.8 MiB |
| Median peak RSS during second collision scan | 1,187.9 MiB | 1,047.5 MiB |

All three paired runs used less peak RSS. The median reduction was 6.0% for the full session and 11.8% during the second collision scan. Median end-to-end time increased by 0.9%. All six runs exported the same 46,373 retained rows and both trace files byte for byte. A separate pair on upstream with scalar tracing took 186.696 → 186.062 seconds and peaked at 3,020.4 → 2,810.0 MiB RSS. Additional upstream repetitions were stopped after the first completed pair. The batched configuration isolates the memory test from the known scalar UID lookup cost.

Set `TEMP`, `TMP`, and `TMPDIR` as in the preceding benchmark. The measured runs set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to 1. Use the [batched hash and trace control](https://github.com/apex-mochen/data-juicer/commit/641edff1fcc7c3ea5601b6a8e5e06080a4c98a0d) and the [same checkout with the band-table patch](https://github.com/apex-mochen/data-juicer/commit/8d71982831326f34714a8f73071e555bece16c0e).

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_chain.py `
  --source ./multilingual.parquet --output ./minhash-band-table-lifetime `
  --before ../standalone-hash-and-trace --after ../standalone-band-table-lifetime `
  --rows 65536 --workers 2 --pairs 3
```

For the independent upstream pair, use `--before` at `dbff2b3`, `--after` at `48b523e`, `--pairs 1`, and a fresh output directory. The scalar UID trace lookup in these checkouts dominated end-to-end time. The integrated comparison uses the same batched lookup in both arms.

To audit the group count with complete tracing, run the 196,608-row `--with-uid` case from the preceding benchmark with the two integration checkouts. Each source has four adjacent copies with unique descending UIDs. Every surviving representative should have a trace record when the trace budget exceeds the number of groups.

The control logged 101,100 groups on this workload. The candidate logged 46,174, matching the 46,174 distinct representatives independently counted in both trace files. The retained and trace exports matched byte for byte. This count audit ran one pair. Its sampled peak RSS was 1,005.4 → 934.4 MiB and wall time was 13.055 → 13.979 seconds.

[Per-run timings, memory samples summarized by phase, and group count audit](results-standalone-minhash-band-lifetime.json)

### Validate the standalone MinHash changes on Ubuntu

[The Ubuntu workflow template](standalone-minhash-linux.yml) pins the original #1283, #1309, and #1310 comparison checkouts. It runs the integrated unit tests, verifies the three raw data digests, and exports JSON metrics for the three public CLI comparisons. It uploads the measurement summaries only. The workflow uses `ubuntu-24.04` and needs the normal GitHub Actions permission to create or update workflow files. The attempted fork push was rejected because the credential lacked `workflow` scope. YAML parsing and shell syntax checks passed locally.

### Cache MinHash signatures without copying other columns

This comparison starts from the [#1283 control](https://github.com/apex-mochen/data-juicer/commit/1de35016e731c62790dfd1572c9691324db7b038) after merging the upstream CPU model cleanup change. Both versions batch signatures and keep the existing sampling and cluster algorithms. The [candidate](https://github.com/apex-mochen/data-juicer/commit/38cdda45e5918b1eaef3aee86167cbd45c1d2ba3) projects the text column for hashing, writes only the signatures to the Arrow cache and appends that column using the existing input buffers. It uses this path for uncompressed, cache-enabled, disk-backed datasets with the default format and physical row ordering, where the original Arrow buffers exceed the size of the raw band signatures. Other inputs continue through the original batch map.

Use the first 16,384 records from the pinned multilingual corpus. The wide case appends a deterministic 16 KiB ASCII metadata field per record. The narrow case uses the source columns. Both arms export the retained rows and a trace capped at 32 groups. Each cold run uses separate directories, then the warm run starts a fresh CLI process with the same dataset cache and a different work directory. The runner checks output and trace fingerprints and reads the Arrow cache schemas and file sizes.

| Input | Median cold CLI | Median warm CLI | Median cold peak RSS | Signature cache size |
| --- | ---: | ---: | ---: | ---: |
| 16 KiB passthrough field | 8.856 → 8.597 s | 5.109 → 5.130 s | 1,518.8 → 1,251.9 MiB | 289.72 → 17.53 MB |
| Source columns | 7.164 → 6.962 s | 3.932 → 3.908 s | 901.2 → 901.2 MiB | 21.21 → 21.21 MB |

Each cell compares three alternating A/B pairs with two workers on Windows. Both cases produced 15,928 retained rows and 32 trace records. The complete retained data and trace JSONL were byte-identical across all twelve sessions per case. The wide case used 94.0% less signature cache space and 17.6% less cold peak RSS, with 3.0% higher median cold throughput. Its warm median was 0.4% slower. Both narrow arms used the same cache schema. The standalone CI runner collected and passed the 14 hash-streaming tests.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_signature_cache.py `
  --source ./multilingual.parquet --output ./minhash-signature-cache `
  --before ../standalone-signature-cache-control --after ../standalone-signature-columns `
  --rows 16384 --payload-bytes 16384 --workers 2 --pairs 3
```

[Per-run timings, cache layouts, and output audit](results-standalone-minhash-signature-cache.json)

### Stream standalone MinHash duplicate traces

A standard duplicate trace exports one pair per sampled group. The streamed path reads only the two rows used by each pair and serializes up to 128 pairs per JSONL write. Direct `process()` callers still receive the sampled groups. The trace writer publishes the file after all batches have been written.

The comparison uses a [control](https://github.com/apex-mochen/data-juicer/commit/0c5ba78ed8880aa51ebfa1f68b3a2bfa71f9643b) combining #1283 and the earlier #1309 head, and the [same checkout with streaming](https://github.com/apex-mochen/data-juicer/commit/5661cf765804bd92db38bb1eaf16aaa467c099fe). The wide workload uses 6,144 source documents copied eight times consecutively with an 8 KiB ASCII metadata field. Each run starts with its own Arrow cache directory. The UID workload uses 49,152 source documents copied four times with sparse descending UIDs and disables operator caching. Both cases run the public standalone CLI with two workers, three alternating A/B pairs, and full trace export on the pinned multilingual corpus.

Time runs from startup through shutdown. The trace phase starts when the collision scan reports its group count and ends when retained dataset export begins. Its peak RSS sums sampled process-tree working sets across selection, trace materialization, and trace writing.

| Workload | Median CLI wall time | Median peak process-tree RSS | Median trace-phase peak RSS | Retained rows / pairs |
| --- | ---: | ---: | ---: | ---: |
| 49,152 rows with an 8 KiB metadata field | 8.194 → 7.490 s | 2,283 → 1,122 MiB | 2,283 → 823 MiB | 6,101 / 6,101 |
| 196,608 rows with descending UIDs | 14.648 → 13.071 s | 956 → 936 MiB | 956 → 779 MiB | 46,174 / 46,174 |

Median throughput increased 9.4% and 12.1% respectively. The wide workload's median trace phase took 1.187 → 0.697 s. Both exports were byte-identical in every pair. The earlier wide pilot shared the Arrow signature cache across runs. The table uses the rerun with six separate cache directories.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-stream-control --after ../standalone-stream-candidate `
  --source ./multilingual.parquet --output ./stream-wide `
  --documents 6144 --copies 8 --payload-bytes 8192 --use-cache --workers 2 --pairs 3
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-stream-control --after ../standalone-stream-candidate `
  --source ./multilingual.parquet --output ./stream-uid `
  --documents 49152 --copies 4 --with-uid --workers 2 --pairs 3
```

For the standalone confirmation, use `7bde1d7` and `40964ba` as the control and candidate, respectively. Run `--documents 16384 --copies 4 --workers 2 --pairs 1` with a fresh output directory. That pair took 22.664 → 22.320 s. Trace-phase peak RSS was 933 → 889 MiB, and whole-job peak RSS was 1,496 → 1,519 MiB. The outputs contained 16,004 identical retained records and trace pairs.

The [three-patch checkout](https://github.com/apex-mochen/data-juicer/commit/ecbcd7a40b21aa2ef8326036bdb73c9445179777) also integrates #1310. The merge resolved the overlapping collision and trace preparation code, and all 63 focused tests passed on that checkout. [Measurements and export audit](results-standalone-minhash-streamed-trace.json)

### Reuse collision edges for consecutive identical signatures

Each band entry leads to the first row with the corresponding key. After a row has joined the components for every key in its signature, a consecutive row with the same signature can join the preceding row once. Its per-band joins would connect those same components. The comparator remembers one signature across Arrow read batches. Distinct signatures perform their original per-band lookups.

The control combines the published batched hash, streamed trace, and band table changes at `ecbcd7a`. The candidate adds consecutive-signature reuse at `7e9f58e`. Both run the normal CLI with the character shingle, permutation and trace settings from [#879](https://github.com/datajuicer/data-juicer/issues/879), two local CPU workers, and operator caching disabled. The fixtures repeat public multilingual texts. The stress workload matches the issue's record count. The issue's input distribution and 64-worker runtime remain specific to the reported job.

| Workload, three A/B pairs each | Median CLI time | Median collision scan | Median process-tree peak RSS |
| --- | ---: | ---: | ---: |
| 196,608 rows, four adjacent copies and descending UIDs | 12.874 → 12.038 s | 1.367 → 0.589 s | 935 → 938 MiB |
| 65,536 rows, four separated copies | 12.248 → 12.238 s | 0.371 → 0.371 s | 904 → 904 MiB |
| 1,500,000 rows, thirty adjacent copies | 28.032 → 20.966 s | 11.162 → 4.580 s | 2,358 → 2,357 MiB |

All adjacent pairs were faster end to end. On the stress workload, median throughput increased by 33.7% and collision-scan time fell by 59.0%. The two arms of each workload produced byte-identical retained and trace files. The stress workload retained 46,952 rows and traced 46,952 groups. A separate pilot on the same Parquet file ran before the three paired measurements.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-stream-all --after ../standalone-adjacent-integrated `
  --source ./multilingual.parquet --output ./adjacent-uid `
  --documents 49152 --copies 4 --with-uid --workers 2 --pairs 3
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-stream-all --after ../standalone-adjacent-integrated `
  --source ./multilingual.parquet --output ./separated `
  --documents 16384 --copies 4 --order separated --workers 2 --pairs 3
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-stream-all --after ../standalone-adjacent-integrated `
  --source ./multilingual.parquet --output ./adjacent-1500000 `
  --documents 50000 --copies 30 --workers 2 --pairs 3
```

Run the standalone #1310 comparison from checkouts `48b523e` and `3e9ffca` with `--documents 8192 --copies 8 --workers 2 --pairs 1` and a fresh output directory. This pair exported 8,100 byte-identical retained rows and trace pairs. The collision scan took 0.981 → 0.748 s, and end-to-end time was 23.061 → 23.162 s. This job used the earlier per-row hash mapping and materialized traces on both sides.

The regression exercises identical signatures spanning a batch boundary, transitive collisions through another band, empty signatures, and sparse descending UIDs. Twenty-one targeted tests passed on #1310 and 64 on the combined checkout. [Per-run timings and output audit](results-standalone-minhash-adjacent-bands.json)


### Reuse MinHash signatures across batches in a worker

Exact texts can repeat far apart when several versions of a corpus are concatenated or when ingestion order interleaves sources. The standalone hash map samples up to 4,096 rows and 16 MiB of source text on large, physically ordered text columns. It enables a cache when the sample contains repeats in different batches of the same contiguous shard. Scalar sampling avoids Arrow's full-column concatenation during chunked `take()`. Each worker stores the exact text as the key and a packed band signature as the value, retaining admitted entries for the life of that shard. The 128 MiB estimated entry budget is divided by the configured worker count. The cache lives only for the map and preserves disk cache fingerprints and trace semantics. [Arrow 26.0.1 take implementation](https://github.com/apache/arrow/blob/apache-arrow-26.0.1/cpp/src/arrow/compute/kernels/vector_selection_take_internal.cc#L504-L530)

The [control](https://github.com/apex-mochen/data-juicer/commit/7e9f58e820fa048078a9992a2bcc0862b5bf879f) and [candidate](https://github.com/apex-mochen/data-juicer/commit/2b1bdd1c864d1fa726b356a1d93a798cc531351b) both include the previous hash, band scan and trace changes. Each test uses the pinned QQP, GSM8K and Chinese PAWS-X source mixture, sparse descending UIDs, two CPU workers, the normal standalone CLI and complete trace export. The persisted operator cache is disabled, and runs within a workload share the Parquet reader cache. Wall time covers startup through shutdown. Peak RSS is the sampled sum across the process tree. Multiple pairs alternate the run order. The one-pair runs and the quoted peak RSS values are local Windows observations.

| Input | A/B pairs | CLI wall time | Throughput in rows/s | Peak process-tree RSS | Retained rows / traces |
| --- | ---: | ---: | ---: | ---: | ---: |
| 196,608 rows, eight separated copies | 3 | 26.801 → 13.440 s | 7,336 → 14,629 (+99.4%) | 937 → 1,015 MiB | 23,737 / 23,737 |
| 196,608 rows, eight adjacent copies | 3 | 9.092 → 9.433 s | 21,625 → 20,843 (-3.6%) | 940 → 949 MiB | 23,737 / 23,737 |
| 49,152 rows, one copy | 3 | 10.695 → 10.524 s | 4,596 → 4,671 (+1.6%) | 901 → 909 MiB | 46,174 / 2,158 |
| 49,152 rows, two copies split across workers | 1 | 11.463 → 10.978 s | 4,288 → 4,477 (+4.4%) | 920 → 909 MiB | 23,737 / 23,737 |
| 1,500,000 rows, thirty separated copies | 1 | 173.669 → 50.247 s | 8,637 → 29,852 (+245.6%) | 2,361 → 2,351 MiB | 46,952 / 46,952 |

On 196,608 separated rows, time from the start of operator processing to clustering fell from 19.845 to 6.576 s. Collision-scan time was 1.598 and 1.608 s. The adjacent and distinct layouts are controls. The workload with two copies assigns one copy to each worker so neither sees a local repeat. It checks the shard-aware sampling in the public CLI.

The 50,000 distinct texts in the stress fixture would require an estimated 70.1 MiB per shard, above its 64 MiB entry budget. An earlier LRU prototype took 168.157 s against 170.921 s in one pair. Its recurring sweeps continually evicted the signatures that the next sweep would need. Retaining admitted entries gives subsequent sweeps hits even when the full working set does not fit. Reuse is limited to admitted entries if the set of hot inputs shifts within a shard.

Both exports matched byte for byte within every workload. A separate hash-map audit compared every band in input UID order across all 196,608 separated rows. The signature digests matched. The focused test suites passed 29 cases on the PR head and 67 on the combined checkout. The standalone runner collected and passed all 17 streaming-shingle cases.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-adjacent-integrated --after ../standalone-cross-batch-integrated `
  --source ./multilingual.parquet --output ./cross-batch-separated `
  --documents 24576 --copies 8 --order separated --with-uid --workers 2 --pairs 3
python benchmarks/document_minhash/audit_standalone_minhash_signatures.py `
  --checkout ../standalone-cross-batch-integrated --source ./cross-batch-separated/input.parquet
```

Use `--order adjacent` with the other arguments unchanged for the adjacent control. Use 49,152 documents and one copy for the distinct control. Use 24,576 documents, two separated copies and one pair for the cross-worker control. The stress case uses 50,000 documents, 30 separated copies and one pair. Run the signature audit on both checkouts and compare the emitted digest. [Per-run timings, memory and output fingerprints](results-standalone-minhash-cross-batch-cache.json)


### Cross-batch signature reuse with four workers

Keep the original [control](https://github.com/apex-mochen/data-juicer/commit/7e9f58e820fa048078a9992a2bcc0862b5bf879f) and [candidate](https://github.com/apex-mochen/data-juicer/commit/2b1bdd1c864d1fa726b356a1d93a798cc531351b) from the two-worker comparison, and run three alternating A/B pairs with four configured workers. The first two inputs reuse the separated-copy and distinct-text fixtures from the preceding section. The third keeps the full pinned QQP, GSM8K and Chinese PAWS-X mixture in source order, with 2,469 exact repeated rows after first occurrences. It contains no injected repeats. All three inputs use descending UIDs, operator caching disabled and full duplicate tracing.

| Input | Median CLI wall time | Throughput change | Median peak process-tree RSS |
| --- | ---: | ---: | ---: |
| 196,608 rows with eight separated copies | 18.292 → 13.461 s | +35.9% | 1,312 → 1,461 MiB |
| 49,152 distinct texts | 8.554 → 8.520 s | +0.4% | 1,268 → 1,277 MiB |
| 97,032 original source rows | 11.626 → 12.192 s | -4.6% | 1,304 → 1,316 MiB |

The original source used a separate Parquet reader cache per run. The other two inputs shared a reader cache across the runs of that input. Retained records and trace output matched byte for byte within every workload. These comparisons vary the algorithm at a fixed worker count. The earlier two-worker runs are useful for seeing the scale of the effect under a different configuration.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-adjacent-integrated --after ../standalone-cross-batch-integrated `
  --source ./multilingual.parquet --output ./four-worker-source `
  --documents 97032 --copies 1 --order source --with-uid --workers 4 --pairs 3 --fresh-reader-cache
```

For the separated input use 24,576 source documents, eight copies and `--order separated`. For the distinct input use 49,152 documents, one copy and `--order adjacent`. The recorded separated and distinct runs omit `--fresh-reader-cache`. [Run timings, peak memory and output fingerprints](results-standalone-minhash-followup.json)

### Reuse collision edges for separated identical signatures

The collision scan joins each row to the first row of its first band. On a first-band collision it can retain the full signature after joining the remaining bands. When a later row matches every band of that retained signature, the earlier collision already connected those bands to the same first-band component. The later row needs only its first-band join. The scan limits retained signatures to a 64 MiB estimated entry budget and releases them before trace and survivor selection. The existing comparison against the immediately preceding signature handles adjacent repeats.

Both the [control](https://github.com/apex-mochen/data-juicer/commit/2b1bdd1c864d1fa726b356a1d93a798cc531351b) and [candidate](https://github.com/apex-mochen/data-juicer/commit/eef264825599e64e124b64b2cdbd6ac7e52cf788) include the cross-batch hash cache, the batched trace and the earlier collision changes. On Windows, use two configured CPU workers, full tracing, descending UIDs and disabled operator caching. Each arm gets a fresh Parquet reader cache. The three A/B pairs per workload alternate run order.

| Input | Median CLI wall time | Median collision scan | Median peak process-tree RSS |
| --- | ---: | ---: | ---: |
| 1,500,000 rows with thirty separated copies | 50.973 → 46.138 s | 16.498 → 10.875 s | 2,380 → 2,445 MiB |
| 196,608 rows with eight adjacent copies | 9.341 → 9.888 s | 0.513 → 0.505 s | 985 → 983 MiB |
| 97,032 original source rows | 15.683 → 16.008 s | 0.460 → 0.445 s | 946 → 947 MiB |

All retained exports and full trace exports matched within each workload. The regression checks first-band collisions with different full signatures, nonadjacent matches, transitive connections and smallest-UID representatives. Fifteen focused tests passed on #1310, 68 on the combined checkout, and the standalone runner passed all 13 cases in the MinHash operator suite.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-cross-batch-integrated --after ../standalone-separated-collisions `
  --source ./multilingual.parquet --output ./separated-collision-stress `
  --documents 50000 --copies 30 --order separated --with-uid --workers 2 --pairs 3 --fresh-reader-cache
```

Use 24,576 documents, eight copies and `--order adjacent` for the adjacent control. Use 97,032 documents, one copy and `--order source` for the original mixture. [Run timings, peak memory and output fingerprints](results-standalone-minhash-followup.json)


### Avoid repeated joins to the same collision target

Once the current row joins an earlier row, the lookup alone suffices when a later band points to the same row. Keep every band lookup and remember the most recent actual join target for the current row. This preserves the lookup entries for new bands. The adjacent-signature shortcut from the earlier #1310 series still applies.

Compare the [earlier scan with the adjacent-signature shortcut](https://github.com/apex-mochen/data-juicer/commit/2b1bdd1c864d1fa726b356a1d93a798cc531351b), the [full-signature cache](https://github.com/apex-mochen/data-juicer/commit/eef264825599e64e124b64b2cdbd6ac7e52cf788) and the [one-target scan](https://github.com/apex-mochen/data-juicer/commit/96331d9bd2bd58e1e969a72a14e00fa8dcba6178) with the same batched hash and trace code. Each workload runs three alternating A/B pairs on Windows with two configured CPU workers, descending UIDs, full duplicate tracing and separate Parquet reader caches. Operator caching is disabled.

| Earlier scan to one-target scan | CLI wall time | Collision scan | Peak process-tree RSS |
| --- | ---: | ---: | ---: |
| 1,500,000 rows with separated copies | 50.563 → 44.740 s | 16.413 → 10.574 s | 2,380 → 2,380 MiB |

| Full-signature cache to one-target scan | CLI wall time | Collision scan | Peak process-tree RSS |
| --- | ---: | ---: | ---: |
| 1,500,000 rows with separated copies | 45.488 → 46.304 s | 10.897 → 10.652 s | 2,445 → 2,380 MiB |
| 196,608 rows with adjacent copies | 9.300 → 9.792 s | 0.508 → 0.504 s | 978 → 982 MiB |
| 97,032 original source rows | 15.739 → 15.891 s | 0.463 → 0.425 s | 947 → 946 MiB |

The independent comparisons below run #1310 directly, with the original per-row hash map and materialized traces. Each uses the [earlier #1310 head](https://github.com/apex-mochen/data-juicer/commit/3e9ffcaecdbc1ca734609da0c2f832c309dc6bd9), two CPU workers and 65,536 rows in eight separated copies. The full-signature-cache comparison uses [its own measured revision](https://github.com/apex-mochen/data-juicer/commit/af83bf6213b6ee3a921893ef563396047c2aeb28). The second uses [the one-target tree](https://github.com/apex-mochen/data-juicer/commit/7a18b7fde6536e9e5ee1fd1416989c4c276749f2). Each comparison has three alternating pairs and builds a fresh Parquet reader cache per run.

| Independent comparison | CLI wall time | Collision scan | Peak process-tree RSS |
| --- | ---: | ---: | ---: |
| Earlier #1310 head to full-signature cache | 24.505 → 23.454 s | 1.037 → 0.807 s | 1,523 → 1,540 MiB |
| Earlier #1310 head to one remembered collision target | 24.505 → 23.276 s | 1.054 → 0.851 s | 1,568 → 1,540 MiB |

The retained JSONL and full trace files match byte for byte across all runs within each workload. The two independent comparisons also share the same input, retained-output and trace digests. The focused regression verifies that a row can reuse a collision target across an intervening new band, link a different component, and later serve as the first row for that new band. All 68 focused integration cases passed.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-separated-collisions --after ../standalone-coalesce-targets `
  --source ./multilingual.parquet --output ./collision-targets-stress `
  --documents 50000 --copies 30 --order separated --with-uid --workers 2 --pairs 3 --fresh-reader-cache
```

To measure the complete improvement from the earlier scan, use the same command with the earlier integrated checkout as `--before`. For the independent comparisons use 8,192 documents, eight separated copies, and the default operator without UIDs. [Per-run timings, memory and export fingerprints](results-standalone-minhash-join-targets.json)


### Keep singleton rows outside the collision forest

After clustering, every ID missing from the union-find parent map is a singleton. The survivor scan reads the existing parent map to keep singletons and roots. It resolves the parent chain only when collecting a trace row within the trace budget. The UID scan records representative positions for collision groups, and the positional variant collects survivors and traces in one pass.

The CLI comparisons use two Windows CPU workers, three alternating A/B pairs, complete duplicate tracing and separate Parquet reader caches. Operator caching is disabled. The integrated comparison adds the survivor selection change to the [earlier integrated checkout](https://github.com/apex-mochen/data-juicer/commit/96331d9bd2bd58e1e969a72a14e00fa8dcba6178). The [candidate integration](https://github.com/apex-mochen/data-juicer/commit/6c80b5ed69293183b8e8abcf3a9b8daa218071b5) retains the earlier batched hashing and collision paths. The independent comparison starts from [the prior #1309 head](https://github.com/apex-mochen/data-juicer/commit/40964bac437a797390d57c67b89b74c2544f16d0) and uses [the new PR head](https://github.com/apex-mochen/data-juicer/commit/9aa3c3e41f2ef3bdd40861a55012905bb7482b09).

| CLI workload | Median CLI wall time | Median trace sampling and selection | Median peak process-tree RSS |
| --- | ---: | ---: | ---: |
| 97,032 source rows, UID operator with integrated optimizations | 16.350 → 15.705 s | 0.120 → 0.108 s | 947 → 947 MiB |
| 1,500,000 separated copies, positional operator with integrated optimizations | 40.389 → 40.561 s | 0.661 → 0.488 s | 2,337 → 2,337 MiB |
| 65,536 source rows, positional operator with #1309 alone | 22.512 → 22.586 s | 0.131 → 0.116 s | 1,536 → 1,532 MiB |

All 18 CLI exports match their respective workload's retained records and full trace byte for byte. The separate selection probe uses one prehashed Arrow table with 1,048,576 rows and 8,192 two-row collision groups, one at the start of every 128 rows. The UID order makes each duplicate appear before its group's representative. Each comparison uses three alternating pairs in separate Windows Python processes. The probe timer and RSS window start as clustering finishes and end when `process()` returns. The oracle checks retained IDs in order and every emitted trace pair.

| Prehashed selection probe | Median selection time | Median process peak RSS during selection |
| --- | ---: | ---: |
| UID, trace limit 16 | 0.940 → 0.820 s | 541 → 420 MiB |
| Positional, trace limit 16 | 0.828 → 0.767 s | 411 → 373 MiB |
| UID, retention only | 0.884 → 0.825 s | 512 → 427 MiB |

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-coalesce-targets --after ../standalone-sparse-survivors `
  --source ./multilingual.parquet --output ./sparse-survivors-source `
  --documents 97032 --copies 1 --order source --with-uid --workers 2 --pairs 3 --fresh-reader-cache
python benchmarks/document_minhash/probe_standalone_minhash_sparse_selection.py `
  --before ../standalone-streamed-trace --after ../standalone-sparse-selection `
  --output ./sparse-selection-probe --variant uid --trace-limit 16
```

For the positional CLI stress case use 50,000 documents, 30 separated copies and the standard operator. The independent comparison keeps 65,536 source rows and the standard operator. The other probe modes use `--variant positional --trace-limit 16` and `--variant uid --trace-limit 0`. The standalone test runner passed all six trace cases, and the targeted and integrated suites passed 45 and 69 cases. [Per-run timings and output checks](results-standalone-minhash-sparse-selection.json)


### Write standalone MinHash band lists directly to Arrow

The Arrow mapper packs each row's band signature into contiguous bytes. It constructs the existing `list<binary>` column from those bytes and offsets. The batch and worker caches can pass a packed signature to the writer without recreating each band's Python bytes object. Other input columns retain their Arrow values. The public map result uses Python access with the same feature types and fingerprint.

Compare the [prior integrated writer](https://github.com/apex-mochen/data-juicer/commit/6c80b5ed69293183b8e8abcf3a9b8daa218071b5) and the [Arrow writer](https://github.com/apex-mochen/data-juicer/commit/4bb8e58422d653c2fbc6f9f3da04995412fc4973) with the same hash and reduction algorithms. Both run the normal CLI with two Windows CPU workers, descending UIDs, disabled operator caching and full duplicate traces. Each workload has three alternating pairs, and every run receives a separate Parquet reader cache.

| CLI workload | Median wall time | Throughput change | Median processing start to clustering | Median peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 1,500,000 rows in separated copies | 45.138 → 43.348 s | +4.1% | 26.094 → 24.048 s | 2,380 → 2,379 MiB |
| 97,032 original source rows | 15.824 → 15.739 s | +0.5% | 10.635 → 10.613 s | 946 → 943 MiB |

Each comparison matched the retained and duplicate-trace JSONL files byte for byte. The separate signature audit hashed every band in UID order for 196,608 rows and matched both digests.

The cache replay compares the [previous #1283 head](https://github.com/apex-mochen/data-juicer/commit/44de5b28da9903c96e887f7c61d103dbed3d4376) and [its Arrow writer follow-up](https://github.com/apex-mochen/data-juicer/commit/cdd3e997eab6b315853b5318b362274ce7677466) directly. Each 16,384-row fixture tests both upgrade and rollback. A fresh CLI process reads the other revision's cache. The narrow and 16 KiB metadata fixtures preserved the signature cache paths, stored sizes, schemas and modification times in both directions. Retained records and trace exports matched. Each cold and warm timing in the cache report represents one run.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-sparse-survivors --after ../standalone-arrow-writer `
  --source ./multilingual.parquet --output ./arrow-writer-separated `
  --documents 50000 --copies 30 --order separated --with-uid --workers 2 --pairs 3 --fresh-reader-cache
python benchmarks/document_minhash/benchmark_standalone_minhash_signature_cache.py `
  --before ../standalone-cross-batch-cache --after ../standalone-arrow-writer-pr `
  --source ./multilingual.parquet --output ./arrow-writer-cache `
  --rows 16384 --workers 2 --pairs 1 --verify-cross-version-cache
```

For the unmodified source order use 97,032 rows, one copy and `--order source`. Run `audit_standalone_minhash_signatures.py` on both integrated checkouts with the 196,608-row separated fixture. The focused suite passed 30 direct tests on each of Datasets 4.7.0 and 4.8.4. Datasets 4.8.4 also passed 70 integrated tests and 18 standalone runner cases. [Per-run timings, signature audit and cache manifests](results-standalone-minhash-arrow-writer.json)

### Compare the three public standalone MinHash PRs with main

The [integration commit](https://github.com/apex-mochen/data-juicer/commit/02b735ab8ab42c0d1adb4105817e89da1fbca4e5) contains the public heads of [#1283](https://github.com/datajuicer/data-juicer/pull/1283), [#1309](https://github.com/datajuicer/data-juicer/pull/1309), and [#1310](https://github.com/datajuicer/data-juicer/pull/1310). Its tree matches the earlier tested integration. The control is [upstream main at dbff2b3](https://github.com/datajuicer/data-juicer/commit/dbff2b3bea7a96c33ab2de163f89c269deab060b).

Both versions ran the UID operator through the normal CLI with sparse descending UIDs, the pinned QQP / GSM8K / Chinese PAWS-X corpus, complete duplicate tracing, two Windows CPU workers, disabled operator caching, and a fresh Parquet reader cache per process. The run uses Python 3.12.14, Datasets 4.8.4 and PyArrow 26.0.1. The clock starts at CLI launch and ends at process exit after both JSONL exports. RSS is the sampled sum for the process tree.

| Input | Complete pairs | CLI wall time | Input rows/s | Trace sampling and survivor selection | Peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 source rows | 3 | 23.826 → 6.119 s | 172 → 669 (3.89×) | 17.077 → 0.006 s | 926 → 893 MiB |
| 16,384 source rows | 1 | 312.661 → 7.662 s | 52 → 2,138 (40.81×) | 302.021 → 0.020 s | 1,045 → 900 MiB |

The first row uses medians of alternating A/B pairs. The second uses the first complete pair. An additional integrated run took about 7.50 s and matched the outputs. The second 16,384-row control was stopped to bound total run time. Every completed run matched its workload's retained records and full trace byte for byte, including 4,075 retained rows and 21 trace records on the small input, and 15,928 retained rows and 391 trace records on the larger input.

In a separate 97,032-row attempt, the upstream control completed hashing and clustering. It was still in trace sampling and survivor selection 609.398 seconds after clustering and was stopped after 641.892 seconds of total CLI time. The stopped run provides a lower bound on baseline time and has no verified export. On this execution path, Datasets projects the UID column again for each scalar access. The integration scans UIDs in batches and reads trace payloads in groups. The table measures the combined effect of all three PRs.

```powershell
python benchmarks/document_minhash/benchmark_standalone_minhash_trace.py `
  --before ../standalone-main --after ../standalone-public-heads `
  --source ./multilingual.parquet --output ./standalone-public-heads-4096 `
  --documents 4096 --copies 1 --order source --with-uid --workers 2 --pairs 3 --fresh-reader-cache
```

For the complete larger pair, use `--documents 16384 --pairs 1` and a fresh output directory. The integration passed 73 directed tests across the MinHash operators and tracer. [Complete runs and stopped control observation](results-standalone-minhash-public-heads.json)

### Measure one-pass serialization of standalone MinHash bands

The [experimental patch](https://github.com/apex-mochen/data-juicer/commit/d693d5263f7dd5df491c43b853b2e12710f137b4) serializes the contiguous prefix of the permutation vector directly in the Arrow mapper. This avoids building one bytes object per band and joining them. The row mapper retains its original output path. The dedicated test checks an unused permutation at the end of the vector, lowercase normalization, an ignored pattern and non-ASCII text.

The control is the [current Arrow-writer integration](https://github.com/apex-mochen/data-juicer/commit/4bb8e58422d653c2fbc6f9f3da04995412fc4973). Each workload has three alternating CLI pairs using the same two-worker configuration and UID recipe as the prior comparison. The largest measurement overlapped in part with the separate 16,384-row baseline job.

| Workload | Median CLI wall time | Median rows/s change | Median processing start to clustering | Median peak process-tree RSS |
| --- | ---: | ---: | ---: | ---: |
| 97,032 source rows | 16.344 → 16.181 s | +1.0% | 10.596 → 10.108 s | 943 → 942 MiB |
| 196,608 separated rows | 11.804 → 11.501 s | +2.6% | 6.359 → 6.134 s | 1,021 → 1,026 MiB |
| 1,500,000 separated rows | 43.372 → 45.333 s | -4.3% | 24.237 → 24.560 s | 2,380 → 2,379 MiB |

All 18 CLI runs matched their workload's retained and trace JSONL digests. The experiment passed 74 focused tests on Datasets 4.8.4, along with all 19 streaming-signature cases in the standalone runner. The direct operator suites on Datasets 4.7.0 passed 29 tests. The smaller workload gains varied by pair, and the largest workload had lower median throughput. The code stays on the benchmark branch.

Use the previous CLI reproduction command with the control and experimental checkouts. The three profiles use `--documents 97032 --copies 1 --order source`, `--documents 24576 --copies 8 --order separated`, and `--documents 50000 --copies 30 --order separated` respectively. [Per-run timing and output audit](results-standalone-minhash-packed-signatures.json)
