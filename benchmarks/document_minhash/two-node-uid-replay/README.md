# Ray MinHash retries and checkpoint ownership on two logical Ray nodes

Tested the combined Data-Juicer checkout at `f4acf416b956b9b667e2706221f854f8c5a8ee52`. Two Ray nodes, each with six CPU slots, ran on one Windows host and shared a local checkpoint directory. The two Ray node IDs were verified before each workload. This setup exercises scheduling across separate Ray workers under a shared-filesystem configuration.

## Retried hash work

The fixture has 16 Parquet files containing 4,096 rows and 1,024 distinct records. UID assignment tasks alternate between the two Ray nodes in this replay. Each operator injects two failures after it sends MinHash bands. For the native operator the replay selects one failure in each allocator range, including the range starting at 2⁶². For the Python operator it selects one failure on each hashing node.

A Ray task can process multiple batches with identical text. Each copy receives a unique suffix that the operator removes during MinHash normalization. The recorder tracks each raw text occurrence and compares its actual UID before failure and after retry. For output validation, the test removes the same suffix and compares the full ID, canonical text and payload against the fixture. The suffix identifies physical copies without changing their deduplication group. Read order across the two nodes is outside the comparison.

| Implementation | Independent sessions | Injected retries | Rows whose UIDs matched on retry | Retried batches that moved to the other node |
| --- | ---: | ---: | ---: | ---: |
| Native | 3 | 6 | 768 | 0 |
| Python | 3 | 6 | 768 | 3 |

All six sessions retained the expected 1,024 logical records and produced the same canonical record digest. The Python scheduler moved one 128-row retry to the other node in each session. The native actor retries ran on the node that started the task. All four native hashing actors participated in each session. The test covers a public output oracle and controlled worker placement. [Earlier checkpoint-integrity replay](../python-uid-integrity/README.md)

## Shared work directory

A gate inside the healthy job's hashing task holds that job open after it has sent bands. A second job in the same directory, with a tolerated upstream error policy, fails during UID assignment. In both implementation pairings, the failed job raised, published no output and left no checkpoint. Its sibling's checkpoint directory survived and the sibling later exported all 1,024 expected records.

The replay covers separately scheduled logical nodes and a shared disk on one host. Timing of network storage and physical host loss requires a different experiment.

## Reproduce

Use Python 3.12.14, Ray 2.52.0, PyArrow 26.0.1, pandas 2.3.3, NumPy 2.2.6 and the Data-Juicer CPU dependencies. Install the native Cython extensions as required for the native operator. Point Python at the tested checkout and choose fresh output directories. Ray cluster mode on Windows requires `RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=1`. Each command starts and shuts down its own two-node cluster.

```powershell
$env:RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER='1'
$env:PYTHONPATH='C:/path/to/tested/data-juicer'
python replay.py native-retry native
python replay.py python-retry python
python overlap.py native-healthy native
python overlap.py python-healthy python
```

[Per-session results and fixture fingerprints](results.json)
