import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.contamination_provenance import contamination_provenance_key


class ContaminationReviewTest(unittest.TestCase):
    def setUp(self):
        script = Path(__file__).resolve().parents[2] / "tools/postprocess/contamination_review.py"
        spec = importlib.util.spec_from_file_location("contamination_review", script)
        self.review = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.review)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "review.parquet"

    def write_shard(self, name, items, row_group_size=2, provenance=None, **writer_options):
        path = self.root / name
        signature = {contamination_provenance_key(StatsKeys.contamination_ratio): provenance} if provenance else {}
        table = pa.Table.from_pylist(
            [
                {
                    "id": row_id,
                    "text": f"document {row_id}",
                    Fields.stats: {
                        StatsKeys.contamination_ratio: ratio,
                        StatsKeys.contamination_ngram_count: count,
                        **signature,
                    },
                }
                for row_id, ratio, count in items
            ]
        )
        pq.write_table(table, path, row_group_size=row_group_size, **writer_options)
        return path

    def test_rank_across_shards_and_keep_full_precision(self):
        shard_a = self.write_shard(
            "a.parquet",
            [(0, 0.3, 999), (1, 1.0, 10), (2, 0.9, 1000), (3, math.nextafter(0.9, 1), 1), (4, math.nan, 1000)],
        )
        shard_b = self.write_shard("b.parquet", [(5, 1.0, 10), (6, 1.0, 11), (7, 0.8, None), (8, 0.1, 0)])
        for budget, expected in [(6, [6, 1, 5, 3, 2, 7]), (10, [6, 1, 5, 3, 2, 7, 4])]:
            with self.subTest(budget=budget):
                count = self.review.build_review_queue(
                    [shard_a, shard_b], self.output, budget=budget, threshold=0.3, batch_size=1
                )
                self.assertEqual(count, len(expected))
                rows = pq.read_table(self.output).to_pylist()
                self.assertEqual([row["id"] for row in rows], expected)
                self.assertEqual([row["text"] for row in rows], [f"document {row_id}" for row_id in expected])
                self.assertEqual(rows[3][Fields.stats][StatsKeys.contamination_ratio], math.nextafter(0.9, 1))

    def test_writes_empty_parquet_with_the_input_schema(self):
        shard = self.write_shard("a.parquet", [(1, 0.0, 0), (2, 0.3, 20)])
        size = self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertEqual(size, 0)
        self.assertEqual(pq.read_table(self.output).schema, pq.read_schema(shard))

    def test_projects_score_leaves_and_preserves_other_selected_stats(self):
        shard = self.root / "wide.parquet"
        row = {
            "id": 7,
            Fields.stats: {
                StatsKeys.contamination_ratio: 0.7,
                StatsKeys.contamination_ngram_count: 17,
                "quality_metrics": [0.125, 0.25, 0.5],
            },
        }
        pq.write_table(pa.Table.from_pylist([row]), shard)
        original = pq.ParquetFile.iter_batches

        def inspect_projection(source, *args, **kwargs):
            for batch in original(source, *args, **kwargs):
                if kwargs.get("columns"):
                    fields = batch.column(Fields.stats).type
                    self.assertEqual(
                        [field.name for field in fields],
                        [StatsKeys.contamination_ratio, StatsKeys.contamination_ngram_count],
                    )
                yield batch

        with patch.object(pq.ParquetFile, "iter_batches", new=inspect_projection):
            self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3)
        self.assertEqual(pq.read_table(self.output).to_pylist(), [row])

    def test_literal_dotted_score_key_is_distinct_from_nested_score(self):
        shard = self.root / "dotted.parquet"
        rows = [
            {"id": 0, Fields.stats: {"audit.ratio": 0.1, "audit": {"ratio": 0.9}}},
            {"id": 1, Fields.stats: {"audit.ratio": 0.9, "audit": {"ratio": 0.1}}},
        ]
        pq.write_table(pa.Table.from_pylist(rows), shard)
        self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3, ratio_key="audit.ratio")
        self.assertEqual(pq.read_table(self.output).to_pylist(), rows[1:])

    def test_review_payload_projection_only_reads_requested_columns(self):
        provenance = "a" * 64
        shard = self.write_shard("input.parquet", [(1, 0.7, 7), (2, 0.8, 8)], provenance=provenance)
        table = (
            pq.read_table(shard)
            .append_column("embedding", pa.array([[0.125], [0.25]]))
            .replace_schema_metadata({b"shared": b"keep", b"pandas": b"full layout"})
        )
        pq.write_table(table, shard)
        options = dict(budget=2, threshold=0.3, require_score_provenance=True, unique_id_key="id")
        self.review.build_review_queue([shard], self.output, **options)
        expected = pq.read_table(self.output).select(["text", Fields.stats])
        original = pq.ParquetFile.iter_batches
        read_columns = []

        def inspect_projection(source, *args, **kwargs):
            read_columns.append(kwargs["columns"])
            yield from original(source, *args, **kwargs)

        with patch.object(pq.ParquetFile, "iter_batches", new=inspect_projection):
            self.review.build_review_queue([shard], self.output, payload_columns=["text"], **options)
        self.assertEqual(read_columns[-1], ["text", Fields.stats])
        self.assertTrue(all(columns is not None and "embedding" not in columns for columns in read_columns))
        result = pq.read_table(self.output)
        self.assertEqual(result.schema.metadata, {b"shared": b"keep"})
        self.assertTrue(result.equals(expected))

        previous = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "unknown review payload columns: typo"):
            self.review.build_review_queue([shard], self.output, payload_columns=["typo"], **options)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_review_payload_projection_preserves_literal_dotted_names(self):
        shard = self.write_shard("input.parquet", [(1, 0.7, 7), (2, 0.8, 8)])
        table = pq.read_table(shard)
        table = table.append_column("source", pa.array([{"name": "nested-a"}, {"name": "nested-b"}]))
        table = table.append_column("source.name", pa.array(["literal-a", "literal-b"]))
        pq.write_table(table, shard)
        self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3, payload_columns=["source.name"])
        queue = pq.read_table(self.output)
        self.assertEqual(queue.schema.names, [Fields.stats, "source.name"])
        self.assertEqual(queue["source.name"].to_pylist(), ["literal-b", "literal-a"])

    def test_batch_shortlist_preserves_ties_at_the_budget_cutoff(self):
        high_count = 2**53 + 1
        shard_a = self.write_shard(
            "a.parquet",
            [
                (0, math.nan, high_count + 3),
                (1, 1.0, high_count - 1),
                (2, 1.0, high_count),
                (3, 1.0, high_count),
                (4, 1.0, high_count),
                (5, 1.0, None),
            ],
            row_group_size=6,
        )
        shard_b = self.write_shard("b.parquet", [(6, 1.0, high_count + 1), (7, 1.0, high_count)])
        self.review.build_review_queue([shard_a, shard_b], self.output, budget=3, threshold=0.3, batch_size=6)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [6, 2, 3])

    def test_filled_cutoff_prunes_later_ties_and_keeps_unsigned_count_improvements(self):
        high = 2**63
        stats = pa.struct(
            [
                (StatsKeys.contamination_ratio, pa.float32()),
                (StatsKeys.contamination_ngram_count, pa.uint64()),
            ]
        )
        schema = pa.schema([("id", pa.string()), ("payload", pa.string()), (Fields.stats, stats)])

        def write(name, rows):
            path = self.root / name
            table = pa.Table.from_pylist(
                [
                    {
                        "id": identity,
                        "payload": payload,
                        Fields.stats: {
                            StatsKeys.contamination_ratio: ratio,
                            StatsKeys.contamination_ngram_count: count,
                        },
                    }
                    for identity, payload, ratio, count in rows
                ],
                schema=schema,
            )
            pq.write_table(table, path)
            return path

        before = write("before.parquet", [("top", "old", 1.0, high + 20), ("early", "tie", 0.9, high + 1)])
        after = write(
            "after.parquet",
            [
                ("tied", "later-tie", 0.9, high + 1),
                ("winner", "higher-count", 0.9, high + 2),
                ("top", "new", 1.0, high + 21),
            ],
        )
        original = self.review._shortlist_batch
        pruned = []

        def track_cutoff(rejected, scores, counts, budget, identities=None, *, cutoff=None):
            rows, ranks, hits = original(rejected, scores, counts, budget, identities, cutoff=cutoff)
            if cutoff is not None:
                pruned.append((len(rejected), rows.to_pylist()))
            return rows, ranks, hits

        for unique_id_key, expected in ((None, ["new", "old"]), ("id", ["new", "higher-count"])):
            with (
                self.subTest(unique_id_key=unique_id_key),
                patch.object(self.review, "_shortlist_batch", new=track_cutoff),
            ):
                self.review.build_review_queue(
                    [before, after], self.output, budget=2, threshold=0.3, unique_id_key=unique_id_key
                )
                self.assertEqual(pq.read_table(self.output)["payload"].to_pylist(), expected)
        self.assertEqual([num_rows for num_rows, _ in pruned], [3, 3])
        self.assertTrue(all(set(rows) == {1, 2} for _, rows in pruned))

    def test_cutoff_preserves_nan_ties_at_negative_infinity(self):
        rows, scores, counts = self.review._shortlist_batch(
            pa.array([0, 1, 2, 3]),
            pa.array([math.nan, -math.inf, math.nan, 0.9]),
            pa.array([3, 3, 4, 0], type=pa.uint64()),
            budget=4,
            cutoff=(-math.inf, 3),
        )
        self.assertEqual(rows.to_pylist(), [2, 3])
        self.assertTrue(math.isnan(scores[0].as_py()))
        self.assertEqual(counts.to_pylist(), [4, 0])

    def test_rejects_duplicate_inputs_and_output_alias(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10)])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.review.build_review_queue([shard, shard], self.output, budget=319, threshold=0.3)
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.review.build_review_queue([shard], shard, budget=319, threshold=0.3)

    def test_incomplete_scores_leave_the_existing_queue_intact(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10), (2, None, 5)])
        self.output.write_bytes(b"existing output")
        with self.assertRaisesRegex(ValueError, "missing contamination ratio"):
            self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_validates_provenance_across_encodings_and_below_threshold(self):
        first = self.write_shard(
            "a.parquet", [(1, 0.8, 15)], provenance="a" * 64, use_dictionary=False, compression="NONE"
        )
        equivalent = self.write_shard("b.parquet", [(2, 0.7, 10)], provenance="a" * 64)
        other_reference = self.write_shard("c.parquet", [(3, 0.1, 0)], provenance="b" * 64)
        rows = self.review.build_review_queue(
            [first, equivalent], self.output, budget=319, threshold=0.3, require_score_provenance=True
        )
        self.assertEqual(rows, 2)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [1, 2])
        valid_queue = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "score provenance differs"):
            self.review.build_review_queue([first, other_reference], self.output, budget=319, threshold=0.3)
        self.assertEqual(self.output.read_bytes(), valid_queue)

    def test_explicit_provenance_requirement_rejects_legacy_shards(self):
        shard = self.write_shard("a.parquet", [(1, 0.8, 15)])
        with self.assertRaisesRegex(ValueError, "missing score provenance field"):
            self.review.build_review_queue(
                [shard], self.output, budget=319, threshold=0.3, require_score_provenance=True
            )
        self.assertFalse(self.output.exists())

    def test_reserved_suites_share_rows_and_release_unused_slots(self):
        provenance = contamination_provenance_key(StatsKeys.contamination_ratio)
        fixtures = [
            (0, 1.0, 1.0, 100),
            (1, 0.2, 1.0, 92),
            (2, 0.1, 0.98, 98),
            (3, 0.2, 0.97, 97),
            (4, 0.7, 0.1, 7),
            (5, 0.2, 0.1, 2),
        ]
        rows = [
            {
                "id": row_id,
                "text": str(row_id),
                Fields.stats: {
                    StatsKeys.contamination_ratio: max(math_score, language_score),
                    StatsKeys.contamination_ngram_count: count,
                    provenance: "a" * 64,
                    "custom.breakdown": {
                        "suites": {
                            "math.dev": {"ratio": math_score, "ngram_count": count},
                            "language": {"ratio": language_score, "ngram_count": count},
                        }
                    },
                },
            }
            for row_id, math_score, language_score, count in fixtures
        ]
        paths = [self.root / "first.parquet", self.root / "second.parquet"]
        for i, path in enumerate(paths):
            pq.write_table(pa.Table.from_pylist(rows[i::2]), path, row_group_size=2)
        options = dict(budget=4, threshold=0.3, require_score_provenance=True, suite_breakdown_key="custom.breakdown")
        self.review.build_review_queue(paths, self.output, **options)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [0, 1, 2, 3])

        for reservations in ({"math.dev": 2, "language": 2}, {"math.dev": 3}):
            with self.subTest(reservations=reservations):
                self.review.build_review_queue(paths, self.output, **options, suite_reservations=reservations)
                self.assertEqual(pq.read_table(self.output).to_pylist(), [rows[i] for i in (0, 1, 2, 4)])

        repeated = [self.root / f"duplicate-{i}.parquet" for i in range(len(paths))]
        for original, replica in zip(paths, repeated, strict=True):
            replica.write_bytes(original.read_bytes())
        self.review.build_review_queue(
            paths + repeated,
            self.output,
            **options,
            suite_reservations={"math.dev": 2, "language": 2},
            unique_id_key="id",
        )
        self.assertEqual(pq.read_table(self.output).to_pylist(), [rows[i] for i in (0, 1, 2, 4)])

        prior = self.output.read_bytes()
        for reservations, error in (({"math.dev": 5}, "review budget"), ({"unknown": 1}, "unknown scored suite")):
            with self.subTest(reservations=reservations), self.assertRaisesRegex(ValueError, error):
                self.review.build_review_queue(paths, self.output, **options, suite_reservations=reservations)
        self.assertEqual(self.output.read_bytes(), prior)

    def test_unique_review_ranks_distinct_ids_before_batch_cutoff(self):
        first = self.write_shard(
            "first.parquet",
            [(1, 0.99, 99)] * 7 + [(2, 0.88, 8), (3, 0.8, 12)],
            row_group_size=10,
            provenance="a" * 64,
        )
        second = self.write_shard(
            "second.parquet",
            [(2, 0.98, 32), (1, 1.0, 500), (4, 0.95, 12)],
            row_group_size=10,
            provenance="a" * 64,
        )
        # A later occurrence may have a better rank for the same review identity.
        for batch_size in (1, 3, 32):
            self.review.build_review_queue(
                [first, second],
                self.output,
                budget=2,
                threshold=0.3,
                batch_size=batch_size,
                require_score_provenance=True,
                unique_id_key="id",
            )
            queue = pq.read_table(self.output)
            self.assertEqual(queue["id"].to_pylist(), [1, 2])
            self.assertEqual(
                [row[StatsKeys.contamination_ngram_count] for row in queue[Fields.stats].to_pylist()], [500, 32]
            )

    def test_unique_review_rejects_missing_identity_without_replacing_queue(self):
        path = self.write_shard("scored.parquet", [(1, 0.8, 8), (None, 0.1, 0)], provenance="a" * 64)
        self.output.write_bytes(b"previous review")
        with self.assertRaisesRegex(ValueError, "missing record ID"):
            self.review.build_review_queue([path], self.output, budget=2, threshold=0.3, unique_id_key="id")
        self.assertEqual(self.output.read_bytes(), b"previous review")

    def test_unique_shortlist_bounds_stale_priorities(self):
        shortlist = self.review._UniqueShortlist(2)
        for step in range(100):
            item = self.review.Candidate(1.0, step, 0, 0, step, "retry")
            shortlist.add(item.priority(), item)
        item = self.review.Candidate(0.8, 80, 0, 0, 100, "second")
        shortlist.add(item.priority(), item)
        self.assertEqual(set(shortlist.entries), {"retry", "second"})
        self.assertLessEqual(len(shortlist.heap), 4)

    def test_payload_union_preserves_selected_rows_and_drops_stale_layout_metadata(self):
        first = self.write_shard("first.parquet", [(1, 0.8, 8)], provenance="a" * 64)
        second = self.write_shard("second.parquet", [(2, 0.9, 9)], provenance="a" * 64)
        metadata = {b"shared": b"keep", b"huggingface": b"unexpanded layout"}
        left = (
            pq.read_table(first)
            .append_column("source", pa.array(["reference"]))
            .append_column("audit", pa.nulls(1))
            .replace_schema_metadata(metadata)
        )
        # A column with the same dotted name as a projected score path must be unambiguous.
        dotted = f"{Fields.stats}.{StatsKeys.contamination_ratio}"
        right = (
            pq.read_table(second)
            .select([Fields.stats, "id", "text"])
            .append_column("audit", pa.array([["tested"]]))
            .append_column(dotted, pa.array([123]))
            .replace_schema_metadata(metadata)
        )
        pq.write_table(left, first)
        pq.write_table(right, second)

        opts = dict(budget=2, threshold=0.3, require_score_provenance=True)
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.review.build_review_queue([first, second], self.output, **opts)
        self.assertFalse(self.output.exists())

        self.review.build_review_queue([first, second], self.output, union_payload_columns=True, **opts)
        queue = pq.read_table(self.output)
        self.assertEqual(queue.schema.names, list(left.schema.names) + [dotted])
        self.assertEqual(queue.schema.metadata, {b"shared": b"keep"})
        self.assertEqual(queue["id"].to_pylist(), [2, 1])
        self.assertEqual(queue["source"].to_pylist(), [None, "reference"])
        self.assertTrue(queue.schema.field("audit").type.equals(right.schema.field("audit").type))
        self.assertEqual(queue["audit"].to_pylist(), [["tested"], None])
        self.assertEqual(queue[dotted].to_pylist(), [123, None])
        self.assertEqual(
            queue[Fields.stats].to_pylist(), right[Fields.stats].to_pylist() + left[Fields.stats].to_pylist()
        )

    def test_payload_union_rejects_conflicting_types_and_score_versions_atomically(self):
        first = self.write_shard("first.parquet", [(1, 0.8, 8)], provenance="a" * 64)
        second = self.write_shard("second.parquet", [(2, 0.1, 1)], provenance="b" * 64)
        pq.write_table(pq.read_table(first).append_column("label", pa.array(["review"])), first)
        self.output.write_bytes(b"existing queue")
        options = dict(budget=319, threshold=0.3, require_score_provenance=True, union_payload_columns=True)

        incompatible = self.root / "typed-conflict.parquet"
        pq.write_table(pq.read_table(second).append_column("label", pa.array([123])), incompatible)
        with self.assertRaisesRegex(ValueError, "incompatible payload column"):
            self.review.build_review_queue([first, incompatible], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")
        with self.assertRaisesRegex(ValueError, "score provenance differs"):
            self.review.build_review_queue([first, second], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")

        no_scores = self.root / "no-scores.parquet"
        pq.write_table(pq.read_table(second, columns=["id", "text"]), no_scores)
        with self.assertRaisesRegex(ValueError, "different score columns"):
            self.review.build_review_queue([first, no_scores], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")

    def test_payload_union_matches_reordered_nested_score_fields_by_name(self):
        ratio = StatsKeys.contamination_ratio
        count = StatsKeys.contamination_ngram_count
        provenance = contamination_provenance_key(ratio)
        detail = pa.struct([("left", pa.string()), ("right", pa.int64())])
        fields = [
            pa.field(ratio, pa.float64()),
            pa.field(count, pa.int64()),
            pa.field(provenance, pa.string()),
            pa.field("extra", detail),
        ]
        canonical = pa.struct(fields)
        reordered = pa.struct([pa.field("extra", pa.struct(list(reversed(list(detail))))), *reversed(fields[:-1])])
        first, second = (self.root / name for name in ("first.parquet", "second.parquet"))
        rows = [
            {"id": 1, Fields.stats: {ratio: 0.8, count: 9, provenance: "a" * 64, "extra": {"left": "kept"}}},
            {"id": 2, Fields.stats: {ratio: 0.9, count: 8, provenance: "a" * 64, "extra": None}},
            {
                "id": 3,
                Fields.stats: {ratio: 0.9, count: 10, provenance: "a" * 64, "extra": {"left": "moved", "right": 17}},
            },
        ]

        def table(records, score_type):
            return pa.Table.from_pylist(records, schema=pa.schema([("id", pa.int64()), (Fields.stats, score_type)]))

        pq.write_table(table(rows[:1], canonical), first)
        pq.write_table(table(rows[1:], reordered), second)
        opts = dict(budget=3, threshold=0.3, require_score_provenance=True, payload_columns=["id"])
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.review.build_review_queue([first, second], self.output, **opts)
        self.review.build_review_queue([first, second], self.output, union_payload_columns=True, **opts)
        expected = table([rows[2], rows[1], rows[0]], canonical)
        self.assertTrue(pq.read_table(self.output).equals(expected))

        previous = self.output.read_bytes()
        incompatible = pa.struct([fields[0], pa.field(count, pa.int32()), *fields[2:]])
        pq.write_table(table(rows[1:], incompatible), second)
        with self.assertRaisesRegex(ValueError, "different score columns"):
            self.review.build_review_queue([first, second], self.output, union_payload_columns=True, **opts)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_cli_combines_suite_reservation_payload_union_and_retry_deduplication(self):
        root = Path(__file__).resolve().parents[2]
        provenance = contamination_provenance_key(StatsKeys.contamination_ratio)

        def write(name, records, payload_key, signature="a" * 64):
            table = pa.Table.from_pylist(
                [
                    {
                        "id": identity,
                        "text": identity,
                        payload_key: name,
                        Fields.stats: {
                            StatsKeys.contamination_ratio: ratio,
                            StatsKeys.contamination_ngram_count: int(100 * ratio),
                            provenance: signature,
                            "contamination_breakdown": {
                                "suites": {"math": {"ratio": math_ratio, "ngram_count": int(100 * math_ratio)}}
                            },
                        },
                    }
                    for identity, ratio, math_ratio in records
                ]
            )
            path = self.root / name
            pq.write_table(table, path, row_group_size=2)
            return path

        left = write(
            "left.parquet",
            [("retry", 0.99, 0.96), ("global", 0.98, 0.2), ("ordinary", 0.85, 0.2)],
            "source_note",
        )
        right = write("right.parquet", [("retry", 0.99, 0.96), ("math", 0.75, 0.75)], "audit_note")
        stale = write("stale.parquet", [("below-threshold", 0.2, 0.2)], "audit_note", signature="b" * 64)
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--budget",
            "3",
            "--threshold",
            "0.3",
            "--output",
            str(self.output),
            "--require-score-provenance",
            "--union-payload-columns",
            "--unique-id-key",
            "id",
            "--reserve-suite",
            "math",
            "2",
            "--batch-size",
            "2",
        ]
        shards = ["--shards", str(left), str(right)]
        completed = subprocess.run(command + shards, cwd=root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        queue = pq.read_table(self.output)
        self.assertEqual(queue["id"].to_pylist(), ["retry", "global", "math"])
        self.assertEqual(queue["source_note"].to_pylist(), ["left.parquet", "left.parquet", None])
        self.assertEqual(queue["audit_note"].to_pylist(), [None, None, "right.parquet"])

        selected = command + ["--payload-column", "id", "--payload-column", "audit_note"]
        projected = subprocess.run(selected + shards, cwd=root, capture_output=True, text=True)
        self.assertEqual(projected.returncode, 0, projected.stderr)
        self.assertTrue(pq.read_table(self.output).equals(queue.select(["id", Fields.stats, "audit_note"])))

        previous = self.output.read_bytes()
        rejected = subprocess.run(selected + shards + [str(stale)], cwd=root, capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("score provenance differs", rejected.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_manifest_pins_ties_and_moves_with_shards(self):
        shard_a = self.write_shard("a.parquet", [(1, 0.9, 8)])
        shard_b = self.write_shard("b.parquet", [(2, 0.9, 8)])
        manifest = self.root / "run.json"
        command = [sys.executable, "-m", "tools.postprocess.contamination_review"]
        completed = subprocess.run(
            command + ["--write-shard-manifest", str(manifest), "--shards", str(shard_b), str(shard_a)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        records = json.loads(manifest.read_text(encoding="utf-8"))["shards"]
        self.assertEqual([(record["path"], record["rows"]) for record in records], [("b.parquet", 1), ("a.parquet", 1)])
        moved = self.root / "copied"
        moved.mkdir()
        for path in (shard_a, shard_b, manifest):
            shutil.move(path, moved / path.name)
        completed = subprocess.run(
            command
            + [
                "--shard-manifest",
                str(moved / manifest.name),
                "--budget",
                "1",
                "--threshold",
                "0.3",
                "--output",
                str(self.output),
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])

    def run_evidence(self, reference, *options):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.postprocess.contamination_reference_evidence",
                "--reference",
                str(reference),
                "--output",
                str(self.output),
                "--ngram-size",
                "2",
                *map(str, options),
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )

    def test_reference_evidence_tracks_single_document_matches(self):
        reference = self.root / "reference.jsonl"
        reference.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in ("abc", "cdef", "  ＷＸＹＺ  ", "wxyz")),
            encoding="utf-8",
        )
        candidates = self.write_shard("scored.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        table = pq.read_table(candidates).set_column(1, "text", pa.array(["abcdef", "wxyz"]))
        pq.write_table(table, candidates)
        completed = self.run_evidence(reference, "--candidates", candidates)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        rows = pq.read_table(self.output).to_pylist()
        self.assertEqual([row["id"] for row in rows], [1, 2])
        self.assertEqual(
            rows[0]["reference_evidence"], {"reference_line": 2, "matching_ngram_count": 3, "overlap_ratio": 0.6}
        )
        self.assertEqual(
            rows[1]["reference_evidence"], {"reference_line": 3, "matching_ngram_count": 3, "overlap_ratio": 1.0}
        )
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1, "--certify-tail")
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled boundary can outrank", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

        boundary = self.write_shard("boundary.parquet", [(3, 1.0, 1)])
        boundary_row = pq.read_table(boundary).set_column(1, "text", pa.array(["ab"]))
        pq.write_table(pa.concat_tables([table, boundary_row]), candidates)
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1, "--certify-tail")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()
        reference.write_text(json.dumps({"text": "unrelated"}) + "\n", encoding="utf-8")
        completed = self.run_evidence(reference, "--candidates", candidates)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled overlap differs", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_manifest_evidence_rerank_certifies_before_replacing_output(self):
        reference = self.root / "reference.jsonl"
        reference.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in ("abc", "cdef", "wxyz")),
            encoding="utf-8",
        )
        first = self.write_shard("first.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        second = self.write_shard("second.parquet", [(3, 1.0, 2), (4, 1.0, 1)])
        for path, texts in ((first, ["abcdef", "wxyz"]), (second, ["cde", "ab"])):
            pq.write_table(pq.read_table(path).set_column(1, "text", pa.array(texts)), path)
        manifests = [self.root / name for name in ("first.json", "second.json")]
        for path, manifest in zip((first, second), manifests, strict=True):
            self.review.write_shard_manifest([path], manifest)
        options = [
            "--shard-manifest",
            *manifests,
            "--budget",
            1,
            "--threshold",
            0.3,
            "--unique-id-key",
            "id",
            "--payload-column",
            "id",
            "--payload-column",
            "text",
        ]
        pq.write_table(pa.table({"id": [0]}), self.output)
        previous = self.output.read_bytes()

        completed = self.run_evidence(reference, *options, "--candidate-window", 1)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled boundary can outrank", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

        completed = self.run_evidence(reference, *options, "--candidate-window", 3)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [2])
        metadata = json.loads(result.schema.metadata[b"reference_evidence"])
        self.assertEqual(metadata["certified_candidate_window"], 2)
        self.assertTrue(metadata["certified_against_tail"])

        # The caller can also supply an upper limit beyond the eligible row count.
        completed = self.run_evidence(reference, *options, "--candidate-window", 6)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [2])
        self.assertFalse(json.loads(result.schema.metadata[b"reference_evidence"])["certified_against_tail"])

    def test_batch_evidence_matches_separate_queues(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"abc"}\n{"text":"cdef"}\n{"text":"wxyz"}\n', encoding="utf-8")
        first = self.write_shard("first.parquet", [(1, 1.0, 5), (2, 1.0, 3), (3, 1.0, 1)])
        second = self.write_shard("second.parquet", [(4, 1.0, 3), (5, 1.0, 2), (6, 1.0, 1)])
        for path, texts in ((first, ["abcdef", "wxyz", "ab"]), (second, ["wxyz", "cde", "ab"])):
            pq.write_table(pq.read_table(path).set_column(1, "text", pa.array(texts)), path)
        options = ["--budget", 1, "--certify-tail"]
        expected = {}
        for candidate in (first, second):
            completed = self.run_evidence(reference, "--candidates", candidate, *options)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            expected[candidate.name] = pq.read_table(self.output)
        self.output = self.root / "queues"
        completed = self.run_evidence(reference, "--batch-candidates", first, second, *options)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for name, table in expected.items():
            self.assertTrue(table.equals(pq.read_table(self.output / name), check_metadata=True))

        completed = self.run_evidence(reference, "--batch-candidates", first, second, *options)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("output directory already exists", completed.stderr)
        pq.write_table(pq.read_table(second).slice(0, 1), second)
        self.output = self.root / "failed"
        completed = self.run_evidence(reference, "--batch-candidates", first, second, *options)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("extra pooled-score boundary", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_cohort_manifests_share_evidence_and_publish_only_complete_batches(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"abc"}\n{"text":"cdef"}\n{"text":"wxyz"}\n', encoding="utf-8")
        first = self.write_shard("first.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        boundary = self.write_shard("boundary.parquet", [(3, 1.0, 1)])
        second = self.write_shard("second.parquet", [(4, 1.0, 3), (5, 1.0, 1)])
        for path, texts in ((first, ["abcdef", "wxyz"]), (boundary, ["ab"]), (second, ["wxyz", "ab"])):
            pq.write_table(pq.read_table(path).set_column(1, "text", pa.array(texts)), path)
        manifests = [path.with_suffix(".json") for path in (first, boundary, second)]
        for path, manifest in zip((first, boundary, second), manifests, strict=True):
            self.review.write_shard_manifest([path], manifest)
        opts = ["--candidate-window", 2, "--budget", 1, "--threshold", 0.3]
        cohorts = (manifests[:2], manifests[2:])
        expected = []
        for cohort in cohorts:
            completed = self.run_evidence(reference, "--shard-manifest", *cohort, *opts)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            expected.append(pq.read_table(self.output))
        self.output = self.root / "cohorts"
        cohort_args = ["--cohort-manifests", *cohorts[0], "--cohort-manifests", *cohorts[1]]
        completed = self.run_evidence(reference, *cohort_args, *opts)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for index, table in enumerate(expected, 1):
            self.assertTrue(
                table.equals(pq.read_table(self.output / f"cohort-{index:03d}.parquet"), check_metadata=True)
            )
        self.assertTrue(json.loads(expected[0].schema.metadata[b"reference_evidence"])["certified_against_tail"])
        self.assertFalse(json.loads(expected[1].schema.metadata[b"reference_evidence"])["certified_against_tail"])

        cache = self.root / "cohort-cache.sqlite3"
        for run in ("cold", "warm"):
            self.output = self.root / run
            completed = self.run_evidence(reference, *cohort_args, *opts, "--reference-evidence-cache", cache)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            for index, table in enumerate(expected, 1):
                self.assertTrue(
                    pq.read_table(self.output / f"cohort-{index:03d}.parquet").equals(table, check_metadata=True)
                )
        self.assertTrue(cache.is_file())

        self.output = self.root / "rejected-cohorts"
        pq.write_table(pq.read_table(second).slice(1, 1), second)
        completed = self.run_evidence(reference, *cohort_args, *opts)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("does not match manifest row count or SHA-256", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_exact_reference_cache_reuses_hits_and_repairs_corrupt_records(self):
        fixture = """
import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from tools.postprocess import contamination_reference_evidence as evidence

root = Path(sys.argv[1])
reference = root / "reference.jsonl"
reference.write_text('{"text":"abc"}\\n{"text":"cdef"}\\n{"text":"wxyz"}\\n', encoding="utf-8")
cache = root / "reference-cache.sqlite3"
opts = {"reference_evidence_cache": cache}
initial = ["ABCDEF", "x", "ABCDEF"]
expanded = ["cdef", "ABCDEF", "x", "cdef"]
native = evidence.reference_evidence
scan = evidence._scan_reference_evidence

expected = native(initial, reference, 2, "text")
assert native(initial, reference, 2, "text", **opts) == expected
assert expected[0][0]["reference_line"] == 2
assert expected[0][1]["reference_line"] is None
with patch.object(evidence, "_scan_reference_evidence", side_effect=AssertionError("warm cache scanned references")):
    assert native(initial, reference, 2, "text", **opts) == expected

expected_expanded = native(expanded, reference, 2, "text")
with patch.object(evidence, "_scan_reference_evidence", wraps=scan) as searched:
    assert native(expanded, reference, 2, "text", **opts) == expected_expanded
    assert list(searched.call_args.args[0]) == ["cdef"]

with closing(sqlite3.connect(cache)) as database, database:
    database.execute("UPDATE evidence_cache_v1 SET checksum = ? WHERE candidate = ?",
                     (bytes(32), hashlib.sha256(b"ABCDEF").digest()))
with patch.object(evidence, "_scan_reference_evidence", wraps=scan) as searched:
    assert native(expanded, reference, 2, "text", **opts) == expected_expanded
    assert list(searched.call_args.args[0]) == ["ABCDEF"]

case_sensitive = native(initial, reference, 2, "text", lowercase=False)
assert case_sensitive != expected
assert native(initial, reference, 2, "text", lowercase=False, **opts) == case_sensitive
reference.write_text('{"text":"abcdef"}\\n' + reference.read_text(encoding="utf-8"), encoding="utf-8")
changed = native(initial, reference, 2, "text")
assert changed != expected and changed[0][0]["reference_line"] == 1
assert native(initial, reference, 2, "text", **opts) == changed

def replace_before_scan(*args, **kwargs):
    with reference.open("a", encoding="utf-8") as stream:
        stream.write('{"text":"new candidate"}\\n')
    return scan(*args, **kwargs)

with closing(sqlite3.connect(cache)) as database:
    before = database.execute("SELECT count(*) FROM evidence_cache_v1").fetchone()[0]
    with patch.object(evidence, "_scan_reference_evidence", side_effect=replace_before_scan):
        try:
            native(["never cached"], reference, 2, "text", **opts)
        except ValueError as exc:
            assert "reference file changed" in str(exc)
        else:
            raise AssertionError("a changed reference populated the cache")
    assert database.execute("SELECT count(*) FROM evidence_cache_v1").fetchone()[0] == before
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root.resolve())],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cohorts_verify_shared_shards_once_and_reject_inconsistent_receipts(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"abcde"}\n{"text":"wxyz"}\n', encoding="utf-8")
        for name, item, text in (
            ("shared", (1, 1.0, 1), "ab"),
            ("first", (2, 1.0, 3), "wxyz"),
            ("second", (3, 1.0, 4), "abcde"),
        ):
            shard = self.write_shard(f"{name}.parquet", [item])
            pq.write_table(pq.read_table(shard).set_column(1, "text", pa.array([text])), shard)
            self.review.write_shard_manifest([shard], shard.with_suffix(".json"))

        # Use the CLI's import root, since unittest discovery imports tests/tools as tools.
        fixture = """
import json
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pyarrow.parquet as pq

from tools.postprocess import contamination_reference_evidence as evidence
from tools.postprocess import contamination_review as review

root = Path(sys.argv[1])
reference = root / "reference.jsonl"
first, second, shared = (root / f"{name}.json" for name in ("first", "second", "shared"))
cohorts = [[first, shared], [second, shared]]
options = {"budget": 1, "candidate_window": 2, "threshold": 0.3, "ngram_size": 2}
checks = TestCase()
output = root / "valid-cohorts"
with patch.object(review, "_shard_receipt", wraps=review._shard_receipt) as receipts:
    checks.assertEqual(evidence.rerank_cohort_manifests(cohorts, reference, output, **options), 2)
checks.assertEqual(
    [call.args[0] for call in receipts.call_args_list],
    [path.with_suffix(".parquet") for path in (first, shared, second)],
)
for number, expected_id in enumerate((2, 3), 1):
    checks.assertEqual(pq.read_table(output / f"cohort-{number:03d}.parquet")["id"].to_pylist(), [expected_id])

conflicting = json.loads(shared.read_bytes())
conflicting["shards"][0]["sha256"] = "0" * 64
wrong = root / "wrong.json"
wrong.write_text(json.dumps(conflicting), encoding="utf-8")
output = root / "wrong-cohorts"
with patch.object(evidence, "build_review_queue", wraps=review.build_review_queue) as rank:
    with checks.assertRaisesRegex(ValueError, "does not match manifest row count or SHA-256"):
        evidence.rerank_cohort_manifests([[first, shared], [second, wrong]], reference, output, **options)
rank.assert_not_called()
checks.assertFalse(output.exists())

output = root / "changed-after-staging"
source = shared.with_suffix(".parquet")
original_bytes = source.read_bytes()
stage = review._stage_shared_payloads

def change_shared_shard_after_staging(*args):
    payloads = stage(*args)
    checks.assertIn(source, payloads)
    with source.open("ab") as stream:
        stream.write(b"changed after staging")
    return payloads

with patch.object(evidence, "_stage_shared_payloads", side_effect=change_shared_shard_after_staging):
    with checks.assertRaisesRegex(ValueError, "scored shard, manifest or reference changed"):
        evidence.rerank_cohort_manifests(cohorts, reference, output, **options)
checks.assertFalse(output.exists())
source.write_bytes(original_bytes)

output = root / "changed-cohorts"

def change_shared_shard_after_ranking(*args, **kwargs):
    count = review.build_review_queue(*args, **kwargs)
    with shared.with_suffix(".parquet").open("ab") as stream:
        stream.write(b"changed")
    return count

with patch.object(evidence, "build_review_queue", side_effect=change_shared_shard_after_ranking):
    with checks.assertRaisesRegex(ValueError, "scored shard changed after verifying its receipt"):
        evidence.rerank_cohort_manifests(cohorts, reference, output, **options)
checks.assertFalse(output.exists())
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root.resolve())],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_shared_shortlist_preserves_cohort_order_identity_and_provenance(self):
        fixture = {
            "shared": [(7, 1.0, 20), (7, 1.0, 19), (8, 0.9, 15), (9, 0.4, 2)],
            "first": [(7, 1.0, 20), (8, 0.9, 15), (2, 0.9, 15)],
            "second": [(7, 1.0, 20), (8, 0.9, 15), (3, 0.9, 15)],
            "bad": [(4, 0.1, 1)],
        }
        paths = {}
        manifests = {}
        for name, items in fixture.items():
            path = self.write_shard(f"{name}.parquet", items, provenance=("b" if name == "bad" else "a") * 64)
            table = pq.read_table(path).append_column("origin", pa.repeat(name, len(items)))
            pq.write_table(table, path, row_group_size=2)
            paths[name] = path.resolve()
            manifest = path.with_suffix(".json")
            self.review.write_shard_manifest([path], manifest)
            manifests[name] = manifest

        options = {"budget": 3, "threshold": 0.3, "batch_size": 2, "require_score_provenance": True}
        cohorts = [("first", "shared"), ("shared", "second")]
        for unique_id_key in ("id", None):
            with self.subTest(unique_id_key=unique_id_key):
                shared = {paths["shared"]: None}
                verified = {}
                expected = []
                for names in cohorts:
                    self.review.build_review_queue(
                        None,
                        self.output,
                        shard_manifest=[manifests[name] for name in names],
                        unique_id_key=unique_id_key,
                        **options,
                    )
                    expected.append(pq.read_table(self.output))

                with patch.object(self.review, "_scan_scores", wraps=self.review._scan_scores) as scan:
                    for names, queue in zip(cohorts, expected, strict=True):
                        self.review.build_review_queue(
                            None,
                            self.output,
                            shard_manifest=[manifests[name] for name in names],
                            unique_id_key=unique_id_key,
                            _verified_shard_receipts=verified,
                            _shared_shortlists=shared,
                            **options,
                        )
                        self.assertTrue(pq.read_table(self.output).equals(queue, check_metadata=True))

                self.assertEqual(sum(paths["shared"] in call.args[0] for call in scan.call_args_list), 1)
                self.assertEqual([queue["origin"][0].as_py() for queue in expected], ["first", "shared"])
                previous = self.output.read_bytes()
                with self.assertRaisesRegex(ValueError, "score provenance differs"):
                    self.review.build_review_queue(
                        None,
                        self.output,
                        shard_manifest=[manifests["bad"], manifests["shared"]],
                        unique_id_key=unique_id_key,
                        _verified_shard_receipts=verified,
                        _shared_shortlists=shared,
                        **options,
                    )
                self.assertEqual(self.output.read_bytes(), previous)

    def test_cohort_payload_stages_only_the_union_of_selected_positions(self):
        review = self.review
        shared = self.write_shard("shared.parquet", [(i, 1.0, i) for i in range(1, 8)], row_group_size=2)
        other = self.write_shard("other.parquet", [(10, 1.0, 10)], row_group_size=2)
        full_schema = pq.read_schema(shared)
        schema = pa.schema([full_schema.field("text"), full_schema.field(Fields.stats)])
        row = review._RowLocation
        plans = [
            review._PayloadPlan([shared, other], [row(0, 2, 1), row(1, 0, 0), row(0, 0, 0)], schema, 1, True, True),
            review._PayloadPlan([other, shared], [row(1, 1, 0), row(1, 2, 1), row(0, 0, 0)], schema, 1, True, True),
        ]
        expected = [plan.load() for plan in plans]
        with patch.object(pq, "ParquetFile", wraps=pq.ParquetFile) as reads:
            staged = review._stage_shared_payloads(plans, {shared}, self.root / "staging")
            result = [plan.load(staged) for plan in plans]

        self.assertEqual(set(staged[shared].offsets), {(0, 0), (1, 0), (2, 1)})
        self.assertEqual(sum(call.args[0] == shared for call in reads.call_args_list), 1)
        for actual, baseline in zip(result, expected, strict=True):
            self.assertTrue(actual.equals(baseline, check_metadata=True))

        incompatible = plans[1]._replace(schema=full_schema, align=False, project=False)
        self.assertEqual(review._stage_shared_payloads([plans[0], incompatible], {shared}, self.root / "unused"), {})

    def test_reference_binding_rejects_changed_reference_before_publishing_a_certificate(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"ab"}\n{"text":"ay"}\n', encoding="utf-8")
        changed_reference = self.root / "changed.jsonl"
        changed_reference.write_text(reference.read_text(encoding="utf-8") + '{"text":"wxyz"}\n', encoding="utf-8")
        scored = self.root / "scored.parquet"
        score_fixture = """
import sys
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter
from data_juicer.utils.constant import Fields

op = BenchmarkContaminationFilter(benchmark_path=sys.argv[1], ngram_size=2, record_reference_provenance=True)
rows = [op.compute_stats_single({"id": i, "text": text, Fields.stats: {}})
        for i, text in enumerate(("ab", "ay", "wxyz"), 1)]
inferred = pa.struct(list(pa.Table.from_pylist([row[Fields.stats] for row in rows]).schema))
declared = op._add_stats_column(Dataset.from_dict({"text": ["ab", "ay", "wxyz"]})).data.schema.field(Fields.stats).type
assert inferred == declared
pq.write_table(pa.Table.from_pylist(rows), sys.argv[2])
"""
        completed = subprocess.run(
            [sys.executable, "-c", score_fixture, str(reference), str(scored)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        manifest = self.root / "scored.json"
        self.review.write_shard_manifest([scored], manifest)
        options = ["--shard-manifest", manifest, "--candidate-window", 1, "--budget", 1, "--threshold", 0.3]
        completed = self.run_evidence(changed_reference, *options, "--require-score-provenance")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        legacy = pq.read_table(self.output)
        self.assertEqual(legacy["id"].to_pylist(), [1])
        self.assertTrue(json.loads(legacy.schema.metadata[b"reference_evidence"])["certified_against_tail"])

        rescored = self.root / "rescored.parquet"
        completed = subprocess.run(
            [sys.executable, "-c", score_fixture, str(changed_reference), str(rescored)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        rescored_manifest = self.root / "rescored.json"
        self.review.write_shard_manifest([rescored], rescored_manifest)
        completed = self.run_evidence(
            changed_reference,
            "--shard-manifest",
            rescored_manifest,
            "--candidate-window",
            3,
            "--budget",
            1,
            "--threshold",
            0.3,
            "--require-reference-provenance",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [3])

        completed = self.run_evidence(reference, *options, "--require-reference-provenance")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        verified = pq.read_table(self.output)
        self.assertEqual(verified.to_pylist(), legacy.to_pylist())
        self.assertIn("score_reference_provenance", json.loads(verified.schema.metadata[b"reference_evidence"]))
        previous = self.output.read_bytes()
        for supplied_reference, extra in ((changed_reference, []), (reference, ["--no-lowercase"])):
            completed = self.run_evidence(supplied_reference, *options, "--require-reference-provenance", *extra)
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertIn("reference provenance differs", completed.stderr)
            self.assertEqual(self.output.read_bytes(), previous)

        # A fresh manifest can bind a modified score file. The below-threshold
        # row's provenance still has to match the reference used for this review.
        table = pq.read_table(scored)
        rows = table.to_pylist()
        rows[-1][Fields.stats]["contamination_ratio_reference_provenance"] = "0" * 64
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), scored)
        self.review.write_shard_manifest([scored], manifest)
        self.output = self.root / "rejected-cohorts"
        completed = self.run_evidence(
            reference,
            "--cohort-manifests",
            manifest,
            "--candidate-window",
            1,
            "--budget",
            1,
            "--threshold",
            0.3,
            "--require-reference-provenance",
        )
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("reference provenance differs", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_batched_reference_screen_matches_exact_windows_across_boundaries(self):
        fixture = """
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.postprocess import contamination_reference_evidence as evidence

ref = Path(sys.argv[1])
records = ["012345abc", "DEF678901", None, "  ＡＢ  cde\\u3000f😀gh",
           "aaaaaaaaaaaa", "aaaaaaaaaaaa", "x" * 80 + "LONGTIE", "short longtie"]
raw = "".join(" \\n" if text is None else json.dumps({"text": text}) + "\\n" for text in records).encode()
ref.write_bytes(raw)
texts = ["abcDEF", "ab cde f😀gh", "aaaaaaaa", "LONGTIE", "nonezz"]
for text in (*texts, "\\x1c\\x85 A\\u2028Ｂ\\u3000c "):
    assert evidence._normalize_text(text, True, True) == re.sub(r"\\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()

original = evidence.reference_evidence(texts, ref, 6, "text")
assert original[0][0]["reference_line"] is None
assert original[0][2]["reference_line"] == 5
assert original[0][3]["reference_line"] == 7
assert original[3] == hashlib.sha256(raw).hexdigest()
with patch.object(evidence, "_REFERENCE_BATCH_CHARS", 24):
    with patch.object(evidence, "_screen_reference_batch", wraps=evidence._screen_reference_batch) as screen:
        assert evidence.reference_evidence(texts, ref, 6, "text") == original
        assert screen.call_count > 1
    with patch.object(evidence, "_ngram_bitmap", return_value=np.ones(evidence._NGRAM_BITMAP_SIZE, dtype=np.bool_)):
        assert evidence.reference_evidence(texts, ref, 6, "text") == original
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root / "reference.jsonl")],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_reference_postings_match_exact_sets_with_repeated_grams(self):
        texts = ["aaaa", "abca", "baba", "a", "zz", "abca", "cab", ""]
        references = ["abab", "", "abc", "aaaa", "zz", "abca", "abc", "aaaa"]
        reference = self.root / "reference.jsonl"
        reference.write_text(
            "".join(json.dumps({"text": text}) + "\n" if text else "\n" for text in references),
            encoding="utf-8",
        )

        def grams(text):
            return set(zip(text, text[1:]))

        reference_grams = [grams(text) for text in references]
        union = set().union(*reference_grams)
        query_grams = [grams(text) for text in texts]
        scores = [
            (index, len(query & union) / len(query) if query else 0.0, len(query & union))
            for index, query in enumerate(query_grams)
        ]
        candidates = self.write_shard("candidates.parquet", scores)
        pq.write_table(pq.read_table(candidates).set_column(1, "text", pa.array(texts)), candidates)
        completed = self.run_evidence(reference, "--candidates", candidates)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for row, query in zip(pq.read_table(self.output).to_pylist(), query_grams, strict=True):
            overlaps = [len(query & grams) for grams in reference_grams]
            best = max(overlaps)
            self.assertEqual(
                row["reference_evidence"],
                {
                    "reference_line": overlaps.index(best) + 1 if best else None,
                    "matching_ngram_count": best,
                    "overlap_ratio": best / len(query) if query else 0.0,
                },
            )

    def test_review_reserves_groups_and_fills_unavailable_seats_globally(self):
        first = self.write_shard("first.parquet", [(1, 0.99, 9), (2, 0.98, 8), (3, 0.8, 5)])
        second = self.write_shard("second.parquet", [(4, 0.97, 7), (3, 0.75, 4), (5, 0.77, 6)])
        for path, groups in ((first, ["en", "en", "zh"]), (second, ["en", "zh", "zh"])):
            table = pq.read_table(path).append_column("data.language", pa.array(groups).dictionary_encode())
            pq.write_table(table, path)

        self.review.build_review_queue(
            [first, second],
            self.output,
            budget=3,
            threshold=0.3,
            unique_id_key="id",
            group_key="data.language",
            group_reservations={"zh": 2, "missing": 1},
            payload_columns=["id"],
        )
        queue = pq.read_table(self.output)
        self.assertEqual(queue["id"].to_pylist(), [1, 3, 5])
        self.assertEqual(queue.column_names, ["id", Fields.stats])
        previous = self.output.read_bytes()

        with self.assertRaisesRegex(ValueError, "combined suite and group"):
            self.review.build_review_queue(
                [first, second],
                self.output,
                budget=3,
                threshold=0.3,
                group_key="data.language",
                suite_reservations={"zh": 2},
                group_reservations={"zh": 2},
            )
        self.assertEqual(self.output.read_bytes(), previous)

    def test_review_combines_completed_job_manifests_in_order(self):
        first = self.write_shard("first.parquet", [(1, 0.9, 8)])
        second = self.write_shard("second.parquet", [(2, 0.9, 8)])
        first_manifest = self.root / "first.json"
        second_manifest = self.root / "second.json"
        self.review.write_shard_manifest([first], first_manifest)
        self.review.write_shard_manifest([second], second_manifest)
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--shard-manifest",
            str(second_manifest),
            str(first_manifest),
            "--budget",
            "1",
            "--threshold",
            "0.3",
            "--output",
            str(self.output),
        ]
        completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()

        with self.assertRaisesRegex(ValueError, "provide each scored shard path exactly once"):
            self.review.build_review_queue(
                None, self.output, shard_manifest=[first_manifest, first_manifest], budget=1, threshold=0.3
            )
        self.assertEqual(self.output.read_bytes(), previous)

    def test_manifest_rejects_missing_replaced_or_miscounted_shards(self):
        shard_a = self.write_shard("a.parquet", [(1, 0.9, 8)])
        shard_b = self.write_shard("b.parquet", [(2, 0.9, 8)])
        manifest = self.root / "run.json"
        self.review.write_shard_manifest([shard_a, shard_b], manifest)
        self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        previous = self.output.read_bytes()
        shard_bytes = shard_b.read_bytes()
        shard_b.unlink()
        with self.assertRaises(FileNotFoundError):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        self.write_shard("b.parquet", [(3, 0.9, 8)])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        shard_b.write_bytes(shard_bytes)
        document = json.loads(manifest.read_text(encoding="utf-8"))
        document["shards"][1]["rows"] = 2
        manifest.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "row count"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        document["shards"][1] = document["shards"][0]
        manifest.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)

    def test_id_aware_manifest_ranks_only_the_earliest_identical_shard(self):
        first = self.write_shard("first.parquet", [(1, 0.9, 8), (2, 0.9, 8)])
        retry = self.root / "retry.parquet"
        shutil.copyfile(first, retry)
        other = self.write_shard("other.parquet", [(3, 0.9, 8), (2, 1.0, 9)])
        manifest = self.root / "run.json"
        self.review.write_shard_manifest([retry, other, first], manifest)
        options = dict(budget=3, threshold=0.3, unique_id_key="id")
        self.review.build_review_queue([retry, other, first], self.output, **options)
        expected = pq.read_table(self.output)

        with patch.object(self.review, "_scan_scores", wraps=self.review._scan_scores) as scan:
            self.review.build_review_queue(None, self.output, shard_manifest=manifest, **options)
            self.assertEqual(scan.call_args.args[0], [retry, other])
        self.assertTrue(expected.equals(pq.read_table(self.output), check_metadata=True))
        self.assertEqual(expected["id"].to_pylist(), [2, 1, 3])

        with patch.object(self.review, "_scan_scores", wraps=self.review._scan_scores) as scan:
            self.review.build_review_queue(None, self.output, shard_manifest=manifest, budget=4, threshold=0.3)
            self.assertEqual(scan.call_args.args[0], [retry, other, first])
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2, 1, 2, 3])

        previous = self.output.read_bytes()
        load = self.review._load_candidates

        def replace_skipped_copy(*args):
            queue = load(*args)
            self.write_shard(first.name, [(4, 0.9, 8), (2, 0.9, 8), (5, 0.4, 3)])
            return queue

        with patch.object(self.review, "_load_candidates", side_effect=replace_skipped_copy):
            with self.assertRaisesRegex(ValueError, "changed during selection"):
                self.review.build_review_queue(None, self.output, shard_manifest=manifest, **options)
        self.assertEqual(self.output.read_bytes(), previous)

        self.write_shard(first.name, [(4, 0.9, 8), (2, 0.9, 8)])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.review.build_review_queue(None, self.output, shard_manifest=manifest, **options)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_rejects_replaced_input_before_publishing(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10)])
        load = self.review._load_candidates

        def replace_shard(*args):
            queue = load(*args)
            self.write_shard("a.parquet", [(2, 1.0, 20), (3, 0.8, 15)])
            return queue

        with patch.object(self.review, "_load_candidates", side_effect=replace_shard):
            with self.assertRaisesRegex(ValueError, "changed during selection"):
                self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertFalse(self.output.exists())
