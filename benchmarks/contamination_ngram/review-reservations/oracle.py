"""Differential audit of the public quota selector on on-disk Parquet input."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools.postprocess.contamination_review import build_review_queue

STATS, RATIO, COUNT = "__dj__stats__", "contamination_ratio", "contamination_ngram_count"
SUITES = ["lang", "math"]
GROUPS = ["math", "en"]  # intentionally overlap the 'math' suite name


def answer(rows, budget, threshold, suites, groups, unique):
    eligible = [r for r in rows if not r[STATS][RATIO] <= threshold]

    def pooled(r):
        x = r[STATS][RATIO]
        return (math.inf if math.isnan(x) else -x, -(r[STATS][COUNT] or 0), r["pos"])

    def key(r):
        return r["id"] if unique else r["pos"]

    def top(orig, order, seats):
        kept = {}
        for r in sorted(orig, key=order):
            if len(kept) >= seats:
                break
            kept.setdefault(key(r), r)
        return list(kept.values())

    pinned = []
    for name, seats in suites.items():

        def score(r):
            return r[STATS]["contamination_breakdown"]["suites"][name]

        matches = [r for r in eligible if score(r)["ratio"] > threshold]
        pinned += top(matches, lambda r: (-score(r)["ratio"], -score(r)["ngram_count"], r["pos"]), seats)
    for name, seats in groups.items():
        pinned += top([r for r in eligible if r["category"] == name], pooled, seats)
    selection = {}
    for r in sorted(pinned, key=pooled):
        selection.setdefault(key(r), r)
    for r in sorted(eligible, key=pooled):
        if len(selection) >= budget:
            break
        selection.setdefault(key(r), r)
    return [r["pos"] for r in sorted(selection.values(), key=pooled)], len(pinned) - len({key(r) for r in pinned})


def check_explanations(shards, queue, budget, threshold, suites, groups, unique):
    from reason_oracle import explanations

    oracle = explanations(
        shards,
        budget=budget,
        threshold=threshold,
        suites=suites,
        groups=groups,
        group_key="category",
        unique_id="id" if unique else None,
    )
    if queue["pos"].to_pylist() != [r["representative"]["ordinal"] for r in oracle]:
        raise AssertionError("representative differs from full sort")
    observed = queue["selection_reasons"].to_pylist()
    expected = [
        [
            dict(
                kind=r["kind"], name=r["name"], shard=r["shard"], row_group=r["row_group"], row=r["row_in_group"]
            )
            for r in entry["reasons"]
        ]
        for entry in oracle
    ]
    if observed != expected:
        raise AssertionError(f"observed {observed!r} expected {expected!r}")
    # Each coordinate resolves to the row that won that reservation, even if
    # the output carries another version of its stable ID. The full-sort
    # oracle uses the stored score/count pair for that winning occurrence.
    return len([r for row in observed for r in row])


def run(seed, work, check_reasons=False):
    rand = random.Random(seed)
    dtype = [pa.float16(), pa.float32(), pa.float64()][seed % 3]
    integral = [pa.int64(), pa.uint64(), pa.int32()][seed % 3]
    suites = {s: rand.randint(1, 4) for s in SUITES if rand.random() < 0.8}
    groups = {g: rand.randint(1, 4) for g in GROUPS if rand.random() < 0.8}
    if seed % 6 == 0:
        groups["absent"] = 1
    budget = max(1, sum(suites.values()) + sum(groups.values()) + rand.randrange(0, 10))
    ratios = [
        0.0,
        0.25,
        0.5,
        float(np.nextafter(np.float32(0.5), np.float32(0))),
        float(np.nextafter(np.float32(0.5), np.float32(1))),
        0.75,
        0.75,
        1.0,
        1.0,
        math.nan,
    ]
    threshold = [math.nextafter(0.5, 0), 0.5, math.nextafter(0.5, 1), 0.25, 1.0][seed % 5]
    n = rand.randint(35, 110) if seed % 10 else 380
    rows = []
    cols = [
        (RATIO, dtype),
        (COUNT, integral),
        (
            "contamination_breakdown",
            pa.struct(
                [
                    (
                        "suites",
                        pa.struct(
                            [(name, pa.struct([("ratio", dtype), ("ngram_count", integral)])) for name in SUITES]
                        ),
                    )
                ]
            ),
        ),
    ]
    schema = pa.schema(
        [("pos", pa.int32()), ("id", pa.string()), ("category", pa.string()), (STATS, pa.struct(cols))],
        metadata={b"audit": b"quota-oracle"},
    )
    for i in range(n):
        scores = {k: dict(ratio=rand.choice(ratios), ngram_count=rand.randrange(4)) for k in SUITES}
        rows.append(
            dict(
                pos=i,
                id=str(rand.randrange(max(2, n // 3))),
                category=rand.choice([*GROUPS, "fr", None]),
                **{
                    STATS: {
                        RATIO: rand.choice(ratios),
                        COUNT: rand.choice([None, 0, 1, 1, 2, 3]),
                        "contamination_breakdown": {"suites": scores},
                    }
                },
            )
        )
    table = pa.Table.from_pylist(rows, schema=schema)
    cutpoints = sorted(rand.sample(range(1, n), 2))
    shards = []
    for i, (start, end) in enumerate(zip([0, *cutpoints], [*cutpoints, n])):
        p = work / f"part-{i}.parquet"
        pq.write_table(table.slice(start, end - start), p, row_group_size=rand.choice([5, 7, 19, 127]))
        shards.append(p)
    # Freeze the scalar values at their stored Arrow precision.
    rows = table.to_pylist()
    checksum = hashlib.sha256()
    overlaps = 0
    reason_entries = 0
    for unique in (False, True):
        expected, shared = answer(rows, budget, threshold, suites, groups, unique)
        for batch in [1, 17, 512] if seed % 9 == 0 else [rand.choice([3, 17, 512])]:
            dest = work / "review.parquet"
            build_review_queue(
                shards,
                dest,
                budget=budget,
                threshold=threshold,
                batch_size=batch,
                suite_reservations=suites,
                group_key="category",
                group_reservations=groups,
                unique_id_key="id" if unique else None,
            )
            out = pq.read_table(dest)
            if out["pos"].to_pylist() != expected or not out.schema.equals(schema, check_metadata=True):
                raise AssertionError(
                    dict(
                        seed=seed,
                        dtype=str(dtype),
                        unique=unique,
                        batch=batch,
                        threshold=threshold,
                        budget=budget,
                        suites=suites,
                        groups=groups,
                        got=out["pos"].to_pylist(),
                        expected=expected,
                    )
                )
            if check_reasons:
                build_review_queue(
                    shards,
                    dest,
                    budget=budget,
                    threshold=threshold,
                    batch_size=batch,
                    suite_reservations=suites,
                    group_key="category",
                    group_reservations=groups,
                    unique_id_key="id" if unique else None,
                    explain_selection=True,
                )
                ranked = pq.read_table(dest)
                plain = ranked.drop_columns(["selection_reasons"])
                if not plain.schema.equals(out.schema, check_metadata=True) or json.dumps(
                    plain.to_pylist(), sort_keys=True, default=float
                ) != json.dumps(out.to_pylist(), sort_keys=True, default=float):
                    raise AssertionError("turning on reasons changed the projected output")
                reason_entries += check_explanations(shards, ranked, budget, threshold, suites, groups, unique)
            checksum.update(json.dumps(expected).encode())
        overlaps += shared
    return n, overlaps, checksum.hexdigest(), reason_entries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=180)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check-explanations", action="store_true")
    opts = p.parse_args()
    h = hashlib.sha256()
    n = overlaps = reason_entries = 0
    with tempfile.TemporaryDirectory() as temp:
        for seed in range(opts.seeds):
            count, common, sig, notes = run(seed, Path(temp), opts.check_explanations)
            h.update(sig.encode())
            n += count
            overlaps += common
            reason_entries += notes
    report = dict(
        seeds=opts.seeds,
        source_rows=n,
        queue_exports=2 * (opts.seeds + 2 * ((opts.seeds + 8) // 9)),
        shared_reserved_slots_summed_across_unique_and_positional_runs=overlaps,
        ordered_oracle_digest=h.hexdigest(),
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        product_diff_sha256=hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD", "--", "tools/postprocess/contamination_review.py"])
        ).hexdigest(),
    )
    if opts.check_explanations:
        report["explained_queue_exports"] = report["queue_exports"]
        report["explanation_entries_verified"] = reason_entries
    print(report)
    opts.output.write_text(json.dumps(report, indent=2) + "\n")
