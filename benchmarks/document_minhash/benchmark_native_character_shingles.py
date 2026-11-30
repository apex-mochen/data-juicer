"""Compare two inclusive character-shingle paths with exactly equal shingle sets."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from data_juicer.ops.deduplicator.tokenize import character_n_grams, n_grams

    def tokenize_then_join(text):
        return n_grams([char.encode("utf-8") for char in text], 6)

    def slice_then_encode(text):
        return character_n_grams(text, 6)

    def fixtures(name):
        for index in range(8192):
            text = hashlib.shake_256(f"{name}-{index}".encode()).hexdigest(32)
            if name == "ascii":
                yield text
            else:
                yield "测试àøдобрый🙂 " + text[:32] + " déjà ありがとうございます"

    variants = (("per_character", tokenize_then_join), ("slice", slice_then_encode))
    report = {"window_size": 6, "scenarios": {}}
    for name in ("ascii", "multilingual"):
        texts = list(fixtures(name))
        for text in texts:
            assert set(tokenize_then_join(text)) == set(slice_then_encode(text))
        times = {arm: [] for arm, _ in variants}
        for pair in range(5):
            for arm, shingle in variants if pair % 2 == 0 else reversed(variants):
                start = perf_counter()
                sum(len(shingle(text)) for text in texts)
                times[arm].append(perf_counter() - start)
        report["scenarios"][name] = {
            "rows": len(texts),
            "expected_shingles_match": True,
            "seconds": times,
            "median_seconds": {arm: median(samples) for arm, samples in times.items()},
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
