# Recovering an interrupted contamination index build

When an independent scoring job stops while writing a large reference index, the next job for the same reference can recover the staged data under its own cache-key lock. This experiment measures how much data the recovering job rebuilds and leaves on disk, and checks its scores and review queue against a recorded healthy run. It also measures full scoring sessions with healthy cold and warm indexes. [Data-Juicer #1279](https://github.com/datajuicer/data-juicer/pull/1279)

## Workload and independent checks

Each fresh `tools/process_data.py` process indexed 61,843 references and scored 35,189 QQP, GSM8K and Chinese PAWS-X queries, or loaded the index for the same references. Both versions used two processing workers, 13-character n-grams, a contamination threshold of 0.3 and a review budget of 319. A parent process verified the entire scored Parquet, retained Parquet and ranked JSONL against three SHA-256 digests from a previous healthy run. It also checked input order, independently selected the 8,396 retained row IDs and compared all 319 review records against a stable full sort by overlap ratio and matching n-gram count.

For each interruption, the experiment waited for a real writer to flush half a payload or to close a complete staged file, then started an independent follower against the same directory. After the follower attempted to acquire the occupied lock, the parent terminated the writer. Both used the real OS file lock. Counts below represent calls to build reference hashes in the follower. The extra file for an unrelated key survived each replay.

| Interrupted writer | Original follower builds | Recovery follower builds | Bytes left by original | Bytes left by recovery |
| --- | ---: | ---: | ---: | ---: |
| Complete, immediately before publication | 1 | 0 | 36,414,416 | 0 |
| Half of index payload written | 1 | 1 | 18,207,224 | 0 |

Once the follower took ownership, a complete staged index passed its destination-bound checksum and became the published index. A truncated payload failed validation and was rebuilt from the reference. Legacy temporary files already left by older binaries have no cache-key ownership and may still require separate housekeeping. This experiment covers process termination on a local Windows filesystem. Power loss and distributed filesystem locks require separate testing.

Both interruption cases also passed on the final revision with all 35,189 queries. With a live publisher holding the lock, a separate timed-out scorer built its own in-memory index and completed without altering the publisher's staged bytes or modification time. After the publisher was terminated, a fresh process acquired the lock, recovered its staged index and completed with zero rebuilds. Across the original, final and healthy control runs, 20 completed CLI sessions reproduced all three output digests and seven isolated publishers were intentionally terminated.

## Healthy sessions

Whole-session time includes launching a new Python process, operator initialization, scoring, filtering, both Parquet exports, the ranked trace and process exit. A warm session runs immediately after the same version's cold session. The cold/warm labels refer to the persistent reference index on disk. The OS page cache was uncontrolled. Two balanced pairs were timed with alternating order.

| Index state | Original median | Recovery median | Original queries/s | Recovery queries/s | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 25.55 s | 25.88 s | 1,377 | 1,360 | −1.2% |
| Warm | 19.39 s | 19.66 s | 1,815 | 1,790 | −1.3% |

The healthy observations show a small slowdown on this host. Two pairs provide limited precision. The demonstrated benefit occurs after interruption. One earlier pair overlapped other local tests and is included only for output verification. Fault and timeout session durations are diagnostic because concurrent activity varied. The raw records include operator setup time between the two Data-Juicer executor log messages around initialization. [Individual sessions](results.json)

## Reproduction

Prepare `mixed-corpus/input.parquet` using the benchmark's public corpus instructions. Run the following from the benchmark repository root with the measured package versions and the offline CPU dependencies for Data-Juicer. The scoring artifact comparison pins the exact Parquet digests, which can vary across PyArrow releases. [Public input preparation](../README.md#reproduce-the-input)

```python
from pathlib import Path
from runpy import run_path

fixture = Path("index-fixture")
fixture.mkdir()
prepare = run_path("benchmarks/contamination_ngram/benchmark_ngram_cli.py")["prepare"]
prepare(Path("mixed-corpus/input.parquet"), fixture, 35189, 319)
```

Point `baseline`, `initial` and `final` at separate Data-Juicer worktrees on commits `be91476e`, `b08991e6` and `fe4f74a4`. The final revision adds fallback on a staging-stat error. The original paired failure injection used the initial revision, and the supplementary interruption and lock-timeout runs use the final one. Healthy pair 1 used the initial revision and pair 2 used the final revision. The Python scripts below are in this directory. Each output directory must be fresh.

```sh
python benchmarks/contamination_ngram/persistent-index-recovery/replay.py baseline initial index-fixture - initial-run --pairs 2
python benchmarks/contamination_ngram/persistent-index-recovery/replay.py baseline final index-fixture - extra-run --controls-only --start-pair 2 --pairs 1
python benchmarks/contamination_ngram/persistent-index-recovery/replay.py baseline final index-fixture - final-run --candidate-only --pairs 0
python benchmarks/contamination_ngram/persistent-index-recovery/replay.py baseline final index-fixture - timeout-run --timeout-probe
python benchmarks/contamination_ngram/persistent-index-recovery/collect.py initial-run extra-run final-run timeout-run results.json
python benchmarks/contamination_ngram/persistent-index-recovery/standalone.py final coverage.data
```

The replay runs the Data-Juicer CLI on Windows 11 with Python 3.12.14, Datasets 4.7.0, PyArrow 26.0.1, NumPy 2.2.6 and filelock 4.3.1. The wrapper disables automatic dependency installation and stubs model cleanup on this offline CPU-only installation. The operator, reference hashing, scoring workers, index and file operations, trace ranking and exporters execute normally. The standalone wrapper invokes the repository's unittest runner for the contamination filter and applies the same offline and model-cleanup adaptations. Only the timeout probe overrides the wait limit, using zero seconds so the fallback executes while the publisher still holds the real lock.

The scoped standalone regression suite completed 35 tests on the final revision. This includes recovering valid stages, invalid staged data, a key-bound checksum mismatch, lock contention and an unavailable staging path.

A second unmodified run on the final PR checkout passed all 35 operator tests with Datasets 4.8.4, PyArrow 26.0.1 and PyTorch 2.8.0 running on CPU. On the [combined scoring and review checkout](https://github.com/apex-mochen/data-juicer/tree/904178a68565da98bf4aa2a13d9a51f682938615), a clean Python 3.12.14 environment passed 107 standalone checks and one two-CPU Ray export test without model-cleanup overrides. This checkout also includes #1277, #1286 and upstream main at 00191e72. Install the project's Python dependencies with Datasets 4.8.4, PyArrow 26.0.1, pandas 2.3.3, Ray Data 2.52.0 and pytest. From the combined checkout, run the two suites separately with the same interpreter.

```sh
python /path/to/rehearse.py standalone
python /path/to/rehearse.py ray
```
