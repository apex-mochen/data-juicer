import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.combined_logical_filter import KEEP_STAT, CombinedLogicalFilter
from data_juicer.utils.constant import Fields, StatsKeys


class CombinedLogicalFilterTest(unittest.TestCase):
    def test_same_stat_different_fields_in_both_orders(self):
        rows = [
            {"id": "both", "text": "aaaa", "alternate": {"text": "bbbb"}},
            {"id": "left", "text": "aaaa", "alternate": {"text": "b"}},
            {"id": "right", "text": "a", "alternate": {"text": "bbbb"}},
            {"id": "neither", "text": "a", "alternate": {"text": "b"}},
        ]
        for logic, expected in (("and", ["both"]), ("or", ["both", "left", "right"])):
            for fields in (("text", "alternate.text"), ("alternate.text", "text")):
                with self.subTest(logic=logic, fields=fields):
                    filters = [{"text_length_filter": {"text_key": field, "min_len": 4}} for field in fields]
                    op = CombinedLogicalFilter(filters, logical_op=logic, auto_op_parallelism=False, batch_size=3)
                    result = op.run(NestedDataset.from_list(rows))
                    self.assertEqual(list(result["id"]), expected)
                    self.assertTrue(all(stat == {KEEP_STAT: True} for stat in result[Fields.stats]))

    def test_batched_filter_and_single_filter_see_original_metadata(self):
        filters = [{"text_length_filter": {"min_len": 4}}, {"suffix_filter": {"suffixes": ["txt"]}}]
        op = CombinedLogicalFilter(filters, logical_op="and", auto_op_parallelism=False, batch_size=2)
        rows = [
            {"id": 0, "text": "abcd", Fields.suffix: ".txt", Fields.stats: {"quality": 0.8}},
            {"id": 1, "text": "abcd", Fields.suffix: ".pdf", Fields.stats: {"quality": 0.9}},
            {"id": 2, "text": "a", Fields.suffix: ".txt", Fields.stats: {"quality": 1.0}},
        ]
        computed = op.run(NestedDataset.from_list(rows), reduce=False)
        self.assertEqual(
            list(computed[Fields.stats]),
            [
                {"quality": 0.8, KEEP_STAT: True},
                {"quality": 0.9, KEEP_STAT: False},
                {"quality": 1.0, KEEP_STAT: False},
            ],
        )
        self.assertNotIn(StatsKeys.text_len, computed[Fields.stats][0])

    def test_single_entry_point_and_configuration_errors(self):
        filters = [{"text_length_filter": {"min_len": 4}}]
        op = CombinedLogicalFilter(filters)
        self.assertTrue(op.process_single(op.compute_stats_single({"text": "abcd", Fields.stats: {}})))
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            CombinedLogicalFilter()
        with self.assertRaisesRegex(ValueError, "must be 'and' or 'or'"):
            CombinedLogicalFilter(filters, logical_op="xor")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            CombinedLogicalFilter([{"text_length_filter": {}, "suffix_filter": {}}])
