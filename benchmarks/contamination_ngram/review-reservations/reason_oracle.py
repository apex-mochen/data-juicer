"""Full-sort oracle for the source occurrence awarding each distinct review reason."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from oracle import COUNT, RATIO, STATS


def read_occurrences(paths):
    result = []
    for shard_index, path in enumerate(paths):
        reader = pq.ParquetFile(path)
        shard_row = 0
        for row_group in range(reader.num_row_groups):
            for row_in_group, payload in enumerate(reader.read_row_group(row_group).to_pylist()):
                result.append(
                    (
                        payload,
                        dict(
                            shard=shard_index,
                            row_group=row_group,
                            row_in_group=row_in_group,
                            row_in_shard=shard_row,
                            ordinal=len(result),
                        ),
                    )
                )
                shard_row += 1
    return result


def explanations(paths, *, budget, threshold, suites, groups, group_key, unique_id=None):
    eligible = [pair for pair in read_occurrences(paths) if not pair[0][STATS][RATIO] <= threshold]

    def row_key(pair):
        return pair[0][unique_id] if unique_id else pair[1]["ordinal"]

    def scores(pair, kind, name):
        stats = pair[0][STATS]
        if kind == "suite":
            s = stats["contamination_breakdown"]["suites"][name]
            return s["ratio"], s["ngram_count"]
        return stats[RATIO], (stats.get(COUNT) or 0)

    def priority(pair, kind="global", name=None):
        ratio, count = scores(pair, kind, name)
        return (-ratio if not math.isnan(ratio) else math.inf, -count, pair[1]["ordinal"])

    def winners(kind, name, seats):
        rows = eligible
        if kind == "suite":
            rows = [pair for pair in rows if scores(pair, kind, name)[0] > threshold]
        elif kind == "group":
            rows = [pair for pair in rows if pair[0][group_key] == name]
        distinct = {}
        for pair in sorted(rows, key=lambda pair: priority(pair, kind, name)):
            if len(distinct) >= seats:
                break
            distinct.setdefault(row_key(pair), pair)
        return distinct.values()

    def reason(pair, kind, name):
        ratio, count = scores(pair, kind, name)
        return dict(kind=kind, name=name, score=ratio, count=count, **pair[1])

    chosen, reasons = {}, {}
    for kind, quotas in [("suite", suites), ("group", groups)]:
        for name, n in quotas.items():
            for pair in winners(kind, name, n):
                key = row_key(pair)
                reasons.setdefault(key, []).append(reason(pair, kind, name))
                if key not in chosen or priority(pair) < priority(chosen[key]):
                    chosen[key] = pair
    for pair in sorted(eligible, key=priority):
        if len(chosen) >= budget:
            break
        key = row_key(pair)
        if key not in chosen:
            chosen[key] = pair
            reasons[key] = [reason(pair, "global", None)]
    return [
        dict(identity=row_key(pair), representative=pair[1], reasons=reasons[row_key(pair)])
        for pair in sorted(chosen.values(), key=priority)
    ]


def make_fixture(directory, alternate):
    directory.mkdir(parents=True, exist_ok=True)
    specs = [
        ("X", "zh", 0.99, 99, 0.40 if alternate else 0.99, 0.01),
        ("Y", "fr", 1.0, 110, 0.80, 0.10),
        ("X", "en", 1.0, 100, 0.10, 1.0),
        ("W", "fr", 0.98, 98, 0.30, 0.01),
        ("U", "fr", 0.97, 97, 0.20, 0.10),
        ("Z", "zh", 0.64, 64, 0.62, 0.20),
        ("F", "en", 0.85, 85, 0.10, 0.15),
    ]
    rows = []
    for pos, (identity, group, overall, cnt, a, b) in enumerate(specs):
        suites = {
            key: {"ratio": value, "ngram_count": round(100 * value)}
            for key, value in [("A", a), ("B", b), ("other", overall)]
        }
        rows.append(
            {
                "pos": pos,
                "id": identity,
                "category": group,
                STATS: {RATIO: overall, COUNT: cnt, "contamination_breakdown": {"suites": suites}},
            }
        )
    table = pa.Table.from_pylist(rows)
    paths = []
    for part, (start, n) in enumerate([(0, 2), (2, 3), (5, 2)]):
        path = directory / f"scored-{part}.parquet"
        pq.write_table(table.slice(start, n), path, row_group_size=2)
        paths.append(path)
    return paths


def main():
    from tools.postprocess.contamination_review import build_review_queue

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check-explanations", action="store_true")
    args = parser.parse_args()
    results = {}
    by_unique = {}
    for scenario in ("original", "alternate"):
        directory = args.work / scenario
        paths = make_fixture(directory, alternate=scenario == "alternate")
        options = dict(
            budget=4, threshold=0.5, suites={"A": 1, "B": 1}, groups={"zh": 1, "en": 1}, group_key="category"
        )
        results[scenario] = {}
        for mode, key in [("positional", None), ("stable_id", "id")]:
            details = explanations(paths, unique_id=key, **options)
            dest = directory / f"{mode}.parquet"
            build_review_queue(
                paths,
                dest,
                budget=4,
                threshold=0.5,
                suite_reservations=options["suites"],
                group_reservations=options["groups"],
                group_key="category",
                unique_id_key=key,
            )
            out = pq.read_table(dest)
            assert out["pos"].to_pylist() == [r["representative"]["ordinal"] for r in details]
            results[scenario][mode] = dict(
                parquet_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                output_ids=out["id"].to_pylist(),
                explanations=details,
            )
            if key:
                by_unique[scenario] = out
            if args.check_explanations:
                from oracle import check_explanations

                build_review_queue(
                    paths,
                    dest,
                    budget=4,
                    threshold=0.5,
                    suite_reservations=options["suites"],
                    group_reservations=options["groups"],
                    group_key="category",
                    unique_id_key=key,
                    explain_selection=True,
                )
                with_reasons = pq.read_table(dest)
                assert with_reasons.drop_columns(["selection_reasons"]).equals(out, check_metadata=True)
                check_explanations(
                    paths, with_reasons, 4, 0.5, options["suites"], options["groups"], key is not None
                )
                results[scenario][mode]["reason_entries_verified"] = sum(
                    map(len, with_reasons["selection_reasons"].to_pylist())
                )
    assert by_unique["original"].equals(by_unique["alternate"], check_metadata=True)
    assert (
        results["original"]["stable_id"]["parquet_sha256"] == results["alternate"]["stable_id"]["parquet_sha256"]
    )
    assert results["original"]["stable_id"]["explanations"] != results["alternate"]["stable_id"]["explanations"]
    (args.work / "reasons.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    for name, info in results.items():
        print(
            name,
            info["stable_id"]["parquet_sha256"],
            [
                (x["identity"], [(r["kind"], r["name"], r["ordinal"]) for r in x["reasons"]])
                for x in info["stable_id"]["explanations"]
            ],
        )


if __name__ == "__main__":
    main()
