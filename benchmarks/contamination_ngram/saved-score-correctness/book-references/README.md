# Ranking a contamination review queue against long reference documents

Data-Juicer PR #1286 adds the best matching reference line to a scored shortlist. When one JSONL row holds a book, the prior implementation builds a Python set of all distinct character n-grams in that book. This replay compares the previous PR head (`ae97c98d`) and the bounded-window implementation (`cfd98372`) at a 319-example review budget. [Upstream PR](https://github.com/datajuicer/data-juicer/pull/1286)

The 640 candidates comprise 160 direct excerpts, 160 cross-book splices, 160 excerpts with generated noise, and 160 generated nonmatches. The inputs are drawn from the same two fixed public texts. Both arms receive the same scored Parquet shortlist within each scenario. Each book occupies one JSONL row in the long case. The control slices the same books into sections of up to 2,048 raw Unicode characters; the benchmark recalculates the shortlist scores and reference answers for those boundaries. [Pride and Prejudice](https://github.com/GITenberg/Pride-and-Prejudice_1342/blob/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt) · [Moby Dick](https://github.com/GITenberg/Moby-Dick--Or-The-Whale_2701/blob/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt)

| Reference layout | Rows | Longest normalized row | Median seconds, before → after | Candidates/s, before → after | Peak working set MiB, before → after |
|---|---:|---:|---:|---:|---:|
| Book per row | 2 | 1,234,079 characters | 1.348 → 0.970 | 474.67 → 659.69 (+38.98%) | 322.74 → 185.81 |
| Short sections | 967 | 2,020 characters | 0.940 → 0.952 | 681.13 → 672.31 (−1.29%) | 165.55 → 166.04 |

Four before/after pairs per layout alternate execution order. Each timed CLI process opens the scored shortlist and JSONL reference, calculates best-line evidence, reranks, writes Parquet and exits. Wall time includes Python startup and shutdown. The Windows process counter supplies the lifetime peak working set. Each table entry uses the median of four runs. Downloads, deterministic fixture creation and independent verification run outside this interval. The experiment starts at the scored shortlist and measures the local review stage.

The independent reference enumerates normalized 13-character string windows, intersects each candidate set with each reference row, selects the earliest physical JSONL line on ties, and sorts by best overlap and matching count with stable shortlist order. The source JSONL includes blank lines. In four additional untimed CLI invocations, both versions emitted all 640 candidates and matched the oracle for pooled score, best reference line, matching count and overlap ratio, including null best lines. Each of the 16 timed 319-row exports matched the expected IDs, order, payload values, Arrow schema and reference digest metadata. Parquet bytes also agreed across versions within each scenario. The fixture checks lexical overlap and ranking. Semantic relevance and training throughput require separate evaluation. [Raw runs, input fingerprints and output digests](results.json)

## Reproduce

Use two worktrees at the recorded heads in an environment that can import Data-Juicer and its Arrow dependencies. The replay also uses psutil. This run used Windows 11, Python 3.12.14, PyArrow 26.0.1, NumPy 2.2.6, datasets 4.7.0 and psutil 7.2.2. The script downloads the fixed book revisions if absent and verifies their SHA-256 values before constructing either scenario. On Linux it reports sampled RSS, which has a different measurement basis from the Windows lifetime peak.

```bash
git fetch https://github.com/datajuicer/data-juicer.git refs/pull/1286/head
git worktree add --detach ../dj-book-before ae97c98d4d0025b2978c6982c138a84660afe258
git worktree add --detach ../dj-book-after cfd983720a32f9416eabec3428a8be7e53425de1
python replay_books.py --before ../dj-book-before --after ../dj-book-after --work ./book-cache --pairs 4 --output ./book-results.json
```
