# CPU MinHash working-set lifetime during signature reuse

On a cache miss, the CPU implementation in Data-Juicer #1302 keeps the previous document's Python shingle set alive while tokenizing the next miss. A sequence of hits can leave the most recent set alive until the band messages are sent. The patch releases each set after computing the signature and closes the batch cache before actor dispatch. This replay uses the standalone Python Ray operator at commit b39d173. [Base revision](https://github.com/apex-mochen/data-juicer/commit/b39d17350cfcc01b55be5947ec5b43c4558b5970) · [Patch with regression test](release-shingles.patch)

The input is one Arrow batch containing two distinct, seeded 120,000-character documents followed by one normalized repeat of each. Each document produces 119,989 distinct nine-character shingles. The instrument wraps the real tokenizer and numerical signature function, keeps only weak references to their results, and records which objects are still reachable. A local collector receives the normal actor payload. Each byte count sums CPython's reported sizes for a live set and its member byte strings. [Probe](inspect_lifetime.py)

| Sample point | Before | With patch |
|---|---:|---:|
| Live shingle bytes when the second tokenizer invocation returns | 18,468,116 | 9,234,058 |
| Live shingle bytes when the actor payload is submitted | 9,234,058 | 0 |
| Live signature arrays when the actor payload is submitted | 2 | 0 |

The four-row batch emitted identical ordered band bytes and UIDs. These values describe CPython 3.12.14 object lifetimes at two checkpoints. They exclude allocator overhead, Arrow buffers, Ray processes, actor transfer time and peak process RSS. [Before](before.json) · [After](after.json)

## Check batch boundaries and token collisions

The differential replay loads each checkout in a separate interpreter. It compares the complete sequence of band bytes and UIDs for each of three destinations, plus every normalized text passed to the tokenizer. Character, space and punctuation tokenization run across four batch sizes (1, 2, 5 and 18 rows) and three cache budgets (0, 240 and 4,194,304 bytes). All 36 cases matched. The 18 inputs include empty strings, punctuation, case expansion, composed and decomposed characters, CJK text and emoji. Two distinct tokens have the same 32-bit shingle hash. Under the full budget both texts were tokenized and their complete band messages still matched. [Differential replay](compare_routing.py) · [Results](routing.json)

## Reproduce

The following commands start from a Data-Juicer clone containing b39d173 and assume this evidence directory is available at the absolute path in `EVIDENCE`. Use a Python environment with the project's CPU and Ray dependencies. Set `EVIDENCE` before running the commands.

```sh
git worktree add --detach ../minhash-before b39d17350cfcc01b55be5947ec5b43c4558b5970
git worktree add --detach ../minhash-after b39d17350cfcc01b55be5947ec5b43c4558b5970
git -C ../minhash-after apply "$EVIDENCE/release-shingles.patch"
python "$EVIDENCE/inspect_lifetime.py" ../minhash-before before.local.json
python "$EVIDENCE/inspect_lifetime.py" ../minhash-after after.local.json
python "$EVIDENCE/compare_routing.py" ../minhash-before ../minhash-after routing.local.json
(cd ../minhash-after && python -m pytest -q -o addopts= tests/ops/deduplicator/test_ray_bts_minhash_deduplicator.py::RayBTSMinhashStorageTest::test_cpu_minhash_releases_shingles_between_misses_and_signatures_before_send)
```

The targeted regression fails on the base implementation when run with the new test and passes with the fix. The local storage suite selection passed 16 tests with 32 subtests. Six tests requiring live Ray actors were outside that run. Codex implemented the patch and ran these checks. The earlier full-session signature-cache benchmarks measured the earlier implementation.
