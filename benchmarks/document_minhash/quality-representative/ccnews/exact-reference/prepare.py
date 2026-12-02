"""Normalize plain text into row-aligned tokens or cross-check exact joins against brute force."""

import argparse
import itertools
import random
import re
import subprocess
from pathlib import Path

import pyarrow.parquet as pq


def prepare(source, output, count, mode):
    written = 0
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=1024, columns=["text", "row_number"]):
            for row in batch.to_pylist():
                assert row["row_number"] == written
                text = row["text"]
                if mode == "production-space":
                    text = text.lower().replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")
                    tokens = [word for word in text.split(" ") if word]
                else:
                    tokens = re.findall(r"[^\W_]+", text.casefold())
                stream.write(" ".join(tokens) + "\n")
                written += 1
                if count is not None and written == count:
                    return


def differential(executable, work):
    rng = random.Random(20261202)
    thresholds = [(1, 3), (1, 2), (7, 10), (4, 5), (9, 10), (1, 1)]
    work.mkdir()
    for sample in range(16):
        records = [[], [], ["short"]]
        alphabet = [f"t{i}" for i in range(40)]
        for _ in range(60):
            base = rng.choice(records or [alphabet])
            if len(base) < 6:
                base = rng.sample(alphabet, rng.randrange(6, 35))
            base = base.copy()
            if rng.random() < 0.66:
                base[rng.randrange(len(base))] = rng.choice(alphabet)
            if rng.random() < 0.4:
                base += rng.sample(alphabet, rng.randrange(0, 7))
            records.append(base)
        tokens = work / "differential.txt"
        tokens.write_text("".join(" ".join(row) + "\n" for row in records), encoding="utf-8")
        sets = [set(zip(row, row[1:], row[2:], row[3:], row[4:])) for row in records]
        for p, q in thresholds:
            out = work / "matches.tsv"
            subprocess.run([str(executable), str(tokens), str(out), str(p), str(q)], check=True, capture_output=True)
            expected = set()
            for i, j in itertools.combinations(range(len(sets)), 2):
                left, right = sets[i], sets[j]
                if q * len(left & right) >= p * len(left | right):
                    expected.add((i, j))
            reported = [tuple(map(int, line.split("\t")[:2])) for line in out.read_text().splitlines()]
            assert len(reported) == len({tuple(sorted(i)) for i in reported})
            assert set(map(lambda pair: tuple(sorted(pair)), reported)) == expected, (sample, p, q)
    print(f"{16 * len(thresholds)} exhaustive comparisons passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--count", type=int)
    prep.add_argument("--mode", choices=("production-space", "unicode-words"), default="production-space")
    test = commands.add_parser("test")
    test.add_argument("executable", type=Path)
    test.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output, args.count, args.mode)
    else:
        differential(args.executable.resolve(), args.work)
