from random import Random

from compare_optimized import exact_at_least, optimized_pick, pick, verify_small_cases
from replay import jaccard

verify_small_cases()
rng = Random(20261202)
floors = (0.0, 0.5, 0.7, 0.8, 1.0)
for trial in range(128):
    texts, scores, groups = [], [], {}
    for k in range(rng.randrange(1, 5)):
        start = len(texts)
        size = rng.randrange(1, 12)
        groups[start] = list(range(start, start + size))
        for i in range(size):
            row = " ".join(str(rng.randrange(12)) for _ in range(rng.randrange(0, 24)))
            if i and rng.randrange(3) == 0:
                row = rng.choice(texts[start:])
            texts.append(row)
            scores.append(rng.randrange(5) / 5)
    for threshold in floors:
        expected, _ = pick(groups, scores, texts, "coverage", threshold)
        actual, _ = optimized_pick(groups, scores, texts, threshold)
        assert expected == actual, (trial, threshold)
for a in range(14):
    for b in range(14):
        left, right = set(range(a)), set(range(4, 4 + b))
        for threshold in floors:
            counts = {"predicates": 0, "length_rejections": 0, "intersections": 0}
            assert exact_at_least(left, right, threshold, counts) == (jaccard(left, right) >= threshold)
print("640 policy comparisons and 980 Jaccard boundary checks passed")
