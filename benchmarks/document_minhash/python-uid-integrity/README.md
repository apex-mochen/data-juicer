# Reject an incomplete Python Ray MinHash checkpoint

The automatic UID operator commits a Parquet snapshot before it submits MinHash bands. Ray's input error budget can allow an upstream transformation to skip a block. The same allowance previously let a UID checkpoint write appear to succeed with only part of its input. The operator now completes the tolerated upstream plan first and runs the checkpoint, hash preparation and final committed-row filter strictly. A completed snapshot supplies the row count used to check the hash stage. A legitimate zero-row snapshot is handled by the same helper as the native operator.

## What the replay verifies

A local four-CPU Ray cluster reads two Parquet files with 4,096 total rows, made from 1,024 documents with four identical copies each. One control injects an upstream error, where the input budget allows the affected block to be dropped. The other injects an error after UID assignment and before one checkpoint block reaches the writer. Successful exports are compared against the independently generated complete-record set.

| Scenario | Earlier #1301 head | Patched #1301 head |
| --- | --- | --- |
| Healthy input | 1,024 records on every run | Same 1,024 records on every run |
| Error in the UID stage | 3 of 3 sessions report success with only 512 records, leaving one checkpoint file each | 3 of 3 raise, with zero published datasets and zero leftover checkpoint files |
| Caller explicitly permits an upstream skip | 512 expected records | Same 512 records |
| Same input replayed after the fault | 1,024 records | Same 1,024 records |

Three alternating pairs used the same unlimited input budget and global default. A separate patched run used a strict global default and an unlimited input budget, producing the same expected result in all four scenarios. Healthy median elapsed time was 4.470 s before and 4.456 s after. Recovery changed from 3.109 s to 3.364 s. Times cover the operation and export on an already running cluster. They are diagnostic on a single Windows host and are sensitive to startup and task placement. The failed write is intentionally injected. The Parquet writer, operator, Ray and export all execute normally.

## Reproduce

The [raw results](results.json) pin the source revisions. Use Python 3.12.14, Ray 2.52.0, Datasets and the Data-Juicer CPU dependencies, PyArrow 26.0.1, pandas 2.3.3 and NumPy 2.2.6. Run the script from the evidence directory. Point `PYTHONPATH` to the baseline or candidate checkout for each run. Result directories must be fresh.

```sh
PYTHONPATH=/path/to/baseline python replay.py run-before before
PYTHONPATH=/path/to/candidate python replay.py run-after after
PYTHONPATH=/path/to/candidate python replay.py run-mixed-budgets after --default-budget 0
```

## Combined checkout

Commit `92b7e9f979d155b034325661f79477ae434acb1f` integrates both PRs with the ordered filter, shingle normalization and batch-local exact reuse changes. The combined checkout passed 37 targeted tests, including both UID retry paths, a CPU test double for GPU signatures, and empty Parquet export. The public Python Ray CLI exported 1,024 complete records on the nonempty control and one readable zero-row file when the upstream word-count filter rejected everything. The recipe run uses the CPU operator. A physical GPU and cuDF were outside the measured environment.

From the combined checkout, where the native Cython extensions are built, run the CLI reproduction script using a fresh output directory and append `--empty` to exercise the empty case.

```sh
python /path/to/recipe_replay.py run-control
python /path/to/recipe_replay.py run-empty --empty
```
