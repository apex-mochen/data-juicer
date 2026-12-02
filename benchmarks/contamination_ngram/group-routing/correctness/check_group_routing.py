"""Compare stored Arrow groups and stable-ID explanations to the published full sort."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


GROUPS = ["数学", "math", "en"] + [f"domain-{i:02d}" for i in range(28)]
SUITES = ["math", "数学"]
STATS = "__dj__stats__"
RATIO, COUNT = "contamination_ratio", "contamination_ngram_count"


def fixture(root, encoding, count_type, seed):
    rng = random.Random(seed)
    text_type = pa.large_string() if "large" in encoding else pa.string()
    group_type = (
        pa.dictionary(pa.int16(), text_type) if "dict" in encoding else text_type
    )
    suite = pa.struct([("ratio", pa.float64()), ("ngram_count", count_type)])
    stats = pa.struct(
        [
            (RATIO, pa.float64()),
            (COUNT, count_type),
            (
                "contamination_breakdown",
                pa.struct([("suites", pa.struct([(s, suite) for s in SUITES]))]),
            ),
        ]
    )
    schema = pa.schema(
        [("id", pa.string()), ("occ", pa.int64()), ("tag", group_type), (STATS, stats)],
        metadata={b"source": b"encoded-routing-check"},
    )
    labels = [*GROUPS, "", " ", None, "other"]
    hi = (
        (1 << count_type.bit_width) - 1
        if pa.types.is_unsigned_integer(count_type)
        else (1 << (count_type.bit_width - 1)) - 1
    )
    low = 0 if pa.types.is_unsigned_integer(count_type) else -hi - 1
    counts = [low, low + 1, 0, 1, hi - 1, hi]
    ratios = [0.25, 0.5, math.nextafter(0.5, 1), 0.75, 1.0, 1.0, math.nan]
    ordered = []
    paths = []
    for part in range(3):
        local = []
        for n in range(141):
            tag = (
                labels[(n * 11 + part * 3) % len(labels)]
                if n % 2
                else rng.choice(labels)
            )
            score = rng.choice(ratios)
            if "skew" in encoding and n % 5:
                # One hot class has far more eligible rows than seats in one
                # batch. Retried identities occupy its highest tied positions.
                tag = "math"
                score = 1.0
            scores = {
                s: {"ratio": rng.choice(ratios), "ngram_count": rng.choice(counts)}
                for s in SUITES
            }
            row = {
                "occ": len(ordered),
                "id": "r" + str(rng.randrange(63)),
                "tag": tag,
                STATS: {
                    RATIO: score,
                    COUNT: rng.choice([None, *counts]),
                    "contamination_breakdown": {"suites": scores},
                },
            }
            if "skew" in encoding and n % 5 and n % 3:
                row["id"] = "hot-retry"
                row[STATS][COUNT] = hi
            local.append(row)
            ordered.append(row)
        # Each file, and each row group within a file, can encode identical labels with different codes.
        path = root / f"part-{part}.parquet"
        with pq.ParquetWriter(path, schema) as writer:
            for start in range(0, len(local), 47):
                group = local[start : start + 47]
                values = [x["tag"] for x in group]
                if "dict" in encoding:
                    dictionary = [x for x in labels if x is not None]
                    rng.shuffle(dictionary)
                    codes = pa.array(
                        [None if x is None else dictionary.index(x) for x in values],
                        type=pa.int16(),
                    )
                    tags = pa.DictionaryArray.from_arrays(
                        codes, pa.array(dictionary, type=text_type)
                    )
                else:
                    tags = pa.array(values, type=text_type)
                cols = [
                    (
                        tags
                        if field.name == "tag"
                        else pa.array(
                            [row[field.name] for row in group], type=field.type
                        )
                    )
                    for field in schema
                ]
                writer.write_table(pa.Table.from_arrays(cols, schema=schema))
        paths.append(path)
    return paths


def audit(args):
    sys.path.insert(0, str(args.oracle_dir.resolve()))
    from reason_oracle import explanations, read_occurrences
    from tools.postprocess.contamination_review import build_review_queue

    args.work.mkdir(parents=True, exist_ok=True)
    null_dictionary_checks = {}
    for name, typ in [("string", pa.string()), ("large_string", pa.large_string())]:
        labels = pa.DictionaryArray.from_arrays(
            pa.array([3, 0, None, 2, 1, 3], type=pa.int16()),
            pa.array([None, "b", "", "a"], type=typ),
        )
        # This probes the underlying kernels separately. Current Parquet cannot
        # encode an actual null in the dictionary, while null indices do round-trip.
        decoded = pc.cast(labels, typ)
        routed = pc.index_in(
            decoded, value_set=pa.array(["b", "a"], type=typ)
        ).to_pylist()
        assert decoded.to_pylist() == ["a", None, None, "", "b", "a"] and routed == [
            1,
            None,
            None,
            None,
            0,
            1,
        ]
        try:
            pq.write_table(pa.table({"label": labels}), pa.BufferOutputStream())
        except pa.ArrowNotImplementedError as error:
            limitation = str(error)
        else:
            limitation = "writer accepted dictionary null"
        null_dictionary_checks[name] = {
            "decoded": decoded.to_pylist(),
            "group_ordinals": routed,
            "parquet": limitation,
        }
    runs = clean = entries = cli_runs = no_eligible = 0
    digest = hashlib.sha256()
    observed_encodings = {}
    encodings = ["string", "large", "dict-string", "dict-large", "dict-string-skew"]
    for ei, encoding in enumerate(encodings):
        for ci, count_type in enumerate([pa.int64(), pa.uint64()]):
            paths = fixture(args.work, encoding, count_type, 1900 + ei * 10 + ci)
            observed_encodings[encoding] = str(
                pq.ParquetFile(paths[0]).schema_arrow.field("tag").type
            )
            occurrences = read_occurrences(paths)
            for case, (labels, threshold, batch) in enumerate(
                [
                    (GROUPS[:2], 0.5, 13),
                    (GROUPS[:12], math.nextafter(0.5, 0), 16),
                    (GROUPS, 0.25, 256),
                    (GROUPS + [f"absent-{i}" for i in range(50)], 1.0, 29),
                ]
            ):
                # At threshold 1 NaNs are still rejected globally, but no suite can reserve a NaN.
                groups = {name: 1 + i % 2 for i, name in enumerate(labels)}
                suites = {name: 2 for name in SUITES}
                budget = sum(groups.values()) + 4 + 5
                for unique in (False, True):
                    key = "id" if unique else None
                    golden = explanations(
                        paths,
                        budget=budget,
                        threshold=threshold,
                        suites=suites,
                        groups=groups,
                        group_key="tag",
                        unique_id=key,
                    )
                    expected_rows = [
                        occurrences[record["representative"]["ordinal"]][0]
                        for record in golden
                    ]
                    expected_reasons = [
                        [
                            dict(
                                kind=r["kind"],
                                name=r["name"],
                                shard=r["shard"],
                                row_group=r["row_group"],
                                row=r["row_in_group"],
                            )
                            for r in record["reasons"]
                        ]
                        for record in golden
                    ]
                    for explain in (False, True):
                        out = args.work / "out.parquet"
                        use_cli = ci == 0 and case == 2 and unique and explain
                        if use_cli:
                            cmd = [
                                sys.executable,
                                "-m",
                                "tools.postprocess.contamination_review",
                                "--shards",
                                *map(str, paths),
                                "--output",
                                str(out),
                                "--budget",
                                str(budget),
                                "--threshold",
                                str(threshold),
                                "--batch-size",
                                str(batch),
                                "--group-key",
                                "tag",
                                "--unique-id-key",
                                "id",
                                "--explain-selection",
                            ]
                            for kind, items in [("suite", suites), ("group", groups)]:
                                for name, seats in items.items():
                                    cmd += ["--reserve-" + kind, name, str(seats)]
                            subprocess.run(cmd, check=True, capture_output=True)
                            cli_runs += 1
                        else:
                            build_review_queue(
                                paths,
                                out,
                                budget=budget,
                                threshold=threshold,
                                batch_size=batch,
                                suite_reservations=suites,
                                group_reservations=groups,
                                group_key="tag",
                                unique_id_key=key,
                                explain_selection=explain,
                            )
                        table = pq.read_table(out)
                        if explain:
                            assert (
                                table["selection_reasons"].to_pylist()
                                == expected_reasons
                            ), (encoding, ci, case, unique)
                            entries += sum(map(len, expected_reasons))
                            table = table.drop_columns(["selection_reasons"])
                        assert table.schema.equals(
                            pq.ParquetFile(paths[0]).schema_arrow, check_metadata=True
                        )
                        # Preserve all fields, repeated IDs, NaNs and physical row locations.
                        assert json.dumps(
                            table.to_pylist(), sort_keys=True
                        ) == json.dumps(expected_rows, sort_keys=True)
                        digest.update(
                            json.dumps([r["occ"] for r in expected_rows]).encode()
                        )
                        if explain:
                            digest.update(
                                json.dumps(expected_reasons, sort_keys=True).encode()
                            )
                        runs += 1
        # Validate an empty scored input on disk to exercise zero-row output schema.
        empty = args.work / "empty.parquet"
        pq.write_table(pq.ParquetFile(paths[0]).read().slice(0, 0), empty)
        out = args.work / "empty-queue.parquet"
        build_review_queue(
            [empty],
            out,
            budget=50,
            threshold=0.5,
            group_reservations={s: 1 for s in GROUPS},
            group_key="tag",
            unique_id_key="id",
            explain_selection=True,
        )
        assert (
            pq.read_table(out).num_rows == 0
            and "selection_reasons" in pq.read_table(out).schema.names
        )
        clean += 1
        sample = pq.ParquetFile(paths[0]).read()
        finite = pc.is_finite(pc.struct_field(sample[STATS], RATIO))
        finite_only = args.work / "all-accepted.parquet"
        pq.write_table(sample.filter(finite), finite_only)
        assert pq.ParquetFile(finite_only).metadata.num_rows > 0
        build_review_queue(
            [finite_only],
            out,
            budget=50,
            threshold=1.0,
            group_reservations={s: 1 for s in GROUPS},
            group_key="tag",
            unique_id_key="id",
            explain_selection=True,
        )
        assert pq.read_table(out).num_rows == 0
        no_eligible += 1
    summary = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_blob=subprocess.check_output(
            ["git", "hash-object", "tools/postprocess/contamination_review.py"],
            text=True,
        ).strip(),
        pyarrow=pa.__version__,
        nonempty_queue_runs=runs,
        full_cli_runs=cli_runs,
        empty_input_runs=clean,
        nonempty_no_eligible_runs=no_eligible,
        explanation_coordinates_checked=entries,
        in_memory_null_dictionary_checks=null_dictionary_checks,
        stored_group_types=observed_encodings,
        rank_order_and_reason_digest=digest.hexdigest(),
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("work", "oracle-dir", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    audit(parser.parse_args())
