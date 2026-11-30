import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from data_juicer.utils.unittest_utils import TEST_TAG as op_test_tag


class RayBTSMinhashCppDeduplicatorTest(unittest.TestCase):

    def test_calc_minhash_batch_with_multiple_threads(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        pairs = calc_minhash_batch_c(
            [["a"], []],
            10,
            [1, 3],
            [0, 0],
            b"empty",
            [(0, 1), (1, 2)],
            4,
            2,
        )

        self.assertCountEqual(
            pairs,
            [
                (0, b"\x00\x00\x00\x00\x00\x00\x00\x00", 10),
                (0, b"\x01\x00\x00\x00\x00\x00\x00\x00", 10),
                (3, b"empty", 11),
            ],
        )

    def test_calc_minhash_batch_uses_explicit_noncontiguous_uids(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        tokens = [["a"], [], ["b"]]
        settings = ([1, 3], [0, 0], b"empty", [(0, 1), (1, 2)], 4, 2)
        supplied = [2049, (1 << 62) + 1, 1]
        contiguous = calc_minhash_batch_c(tokens, 0, *settings)
        actual = calc_minhash_batch_c(tokens, supplied, *settings)
        self.assertCountEqual(actual, [(partition, key, supplied[uid]) for partition, key, uid in contiguous])
        with self.assertRaisesRegex(ValueError, "one UID per document"):
            calc_minhash_batch_c(tokens, supplied[:2], *settings)

    @op_test_tag("ray")
    def test_run_isolation_with_overlapping_uids_and_lazy_results(self):
        import ray

        from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
            RayBTSMinhashCppDeduplicator,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        first = [{"body": word, "payload": i} for i, word in enumerate(("a" * 16, "b" * 16, "c" * 16))]
        second = [{"body": word, "payload": i} for i, word in enumerate(("d" * 16, "e" * 16, "f" * 16))]
        source_a = ray.data.from_items([first[0], *first], override_num_blocks=1)
        source_b = ray.data.from_items([*second[:2], second[1], second[2]], override_num_blocks=1)

        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
            options = {
                "work_dir": work_dir,
                "text_key": "body",
                "tokenization": "character",
                "window_size": 3,
                "num_permutations": 16,
                "num_bands": 4,
                "num_rows_per_band": 4,
                "union_find_parallel_num": 2,
            }
            first_op = RayBTSMinhashCppDeduplicator(**options)
            second_op = RayBTSMinhashCppDeduplicator(**options)
            first_result = first_op.run(source_a)
            second_result = first_op.run(source_b)
            chained_result = second_op.run(second_result)

            self.assertCountEqual(chained_result.take_all(), second)
            self.assertCountEqual(first_result.take_all(), first)
            self.assertCountEqual(second_result.take_all(), second)
            tmp = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
            self.assertEqual(len(list(tmp.iterdir())), 3)

    @op_test_tag("ray")
    def test_hash_retry_reuses_committed_uids(self):
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        class RetryAfterBands(RuntimeError):
            pass

        @ray.remote(num_cpus=0)
        class Attempts:
            def __init__(self):
                self.uids_by_batch = {}
                self.failed_batch = None

            def record(self, task, texts, uids):
                batch = (task, tuple(texts))
                self.uids_by_batch.setdefault(batch, []).append(list(uids))
                if self.failed_batch is not None:
                    return False
                self.failed_batch = batch
                return True

            def history(self):
                return self.uids_by_batch[self.failed_batch]

        attempts = Attempts.remote()

        class RetryOneBatch(minhash_module.MinhashCalculator):
            def calc_minhash(self, text_list, uids, thread_num=4):
                super().calc_minhash(text_list, uids, thread_num)
                if isinstance(uids, int):
                    uids = range(uids, uids + len(text_list))
                task = ray.get_runtime_context().get_task_id()
                if ray.get(attempts.record.remote(task, text_list.to_pylist(), uids)):
                    raise RetryAfterBands("retry after sending C++ MinHash bands")

        expected = [
            {"body": "abcdefghij" * 3, "payload": "first"},
            {"body": "klmnopqrst" * 3, "payload": "second"},
        ]
        duplicates = [{**row, "body": row["body"] + "!"} for row in expected]
        source = ray.data.from_items(expected + duplicates, override_num_blocks=1)
        context = ray.data.DataContext.get_current()
        previous = context.actor_task_retry_on_errors
        try:
            context.actor_task_retry_on_errors = [RetryAfterBands]
            with (
                TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir,
                patch.object(minhash_module, "MinhashCalculator", RetryOneBatch),
            ):
                op = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    text_key="body",
                    ignore_pattern="!",
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                self.assertCountEqual(op.run(source).take_all(), expected)
                attempts_seen = ray.get(attempts.history.remote())
                self.assertEqual(len(attempts_seen), 2)
                self.assertEqual(attempts_seen[0], attempts_seen[1])
        finally:
            context.actor_task_retry_on_errors = previous
            ray.kill(attempts)

    @op_test_tag("ray")
    def test_bitmap_filter_preserves_row_order_across_uid_partitions(self):
        import pyarrow as pa
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )
        from data_juicer.utils.constant import HashKeys

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        actor_class = minhash_module.define_bts_union_find()
        actors = [actor_class.remote(256, 2, partition, 2, 1, [], 0, []) for partition in range(2)]
        size = minhash_module.BATCH_SIZE
        large = 1 << 62
        duplicate_uids = {15, size + 8, 2 * size + 31, large + 7}
        try:
            ray.get([actors[uid // size % 2].union.remote(uid - 1, uid) for uid in duplicate_uids])
            ray.get([actor.squeeze.remote() for actor in actors])
            filter_rows = minhash_module.MinhashFilter(
                union_find_list=actors,
                max_pending_filter_tasks=1,
                num_filter_task_returns=1,
            )
            uids = [
                size + 8,
                size + 1,
                15,
                2,
                2 * size + 31,
                2 * size,
                size + 10,
                large + 7,
                large + 5,
                3 * size + 10,
                3 * size,
            ]
            identifiers = list(range(len(uids)))
            source = pa.table({HashKeys.uid: uids, "record": identifiers})
            expected = [{"record": index} for index, uid in zip(identifiers, uids) if uid not in duplicate_uids]
            with patch.object(minhash_module.ray, "wait", wraps=ray.wait) as flush:
                actual = filter_rows(source)
                self.assertEqual(actual.to_pylist(), expected)
                empty = filter_rows(source.slice(0, 0))
                self.assertEqual(empty.column_names, ["record"])
                self.assertEqual(len(empty), 0)
                self.assertEqual(flush.call_count, 1)
        finally:
            for actor in actors:
                ray.kill(actor)

    def test_native_shingles_include_exact_and_final_windows(self):
        from data_juicer.ops.deduplicator.tokenize import character_n_grams, n_grams

        self.assertCountEqual(n_grams([b"abc", b"de"], 2), [b"abcde"])
        self.assertCountEqual(n_grams([b"ab", b"c", b"d"], 2, b" "), [b"ab c", b"c d"])
        self.assertCountEqual(n_grams([b"a", b"bc", b"d"], 2, b" "), [b"a bc", b"bc d"])
        self.assertEqual(n_grams([b"too-short"], 2, b" "), [])
        self.assertCountEqual(character_n_grams("ñ中😀", 3), ["ñ中😀".encode()])
        self.assertCountEqual(character_n_grams("ñ中😀Z", 3), ["ñ中😀".encode(), "中😀Z".encode()])
        self.assertEqual(character_n_grams("ß", 2), [])
        self.assertCountEqual(character_n_grams("zzzz", 2), [b"zz"])
        with self.assertRaisesRegex(ValueError, "width must be positive"):
            n_grams([b"a"], 0)
        with self.assertRaisesRegex(ValueError, "width must be positive"):
            character_n_grams("a", 0)

    def test_native_shingles_apply_configured_text_transformation(self):
        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as module,
        )

        tokenizer = Mock()
        tokenizer.encode.return_value = ["▁al", "β", "▁gamma"]
        cases = (
            ("character", "A!BCde", 3, [b"abc", b"bcd", b"cde"]),
            ("space", "ALPHA! beta  GAMMA", 2, [b"alpha beta", b"beta gamma"]),
            ("punctuation", "ALPHA!;beta,GAMMA", 2, [b"alpha beta", b"beta gamma"]),
            ("sentencepiece", "AL! Beta gamma", 2, ["▁alβ".encode(), "β▁gamma".encode()]),
        )
        ray_runtime = Mock()
        ray_runtime.get_runtime_context.return_value.get_node_id.return_value = "test-node"
        with (
            patch.object(module, "ray", ray_runtime),
            patch.object(module, "prepare_sentencepiece_model", return_value=tokenizer),
        ):
            for mode, text, width, expected in cases:
                with self.subTest(mode=mode):
                    calculator = module.MinhashCalculator(
                        hash_aggregators_by_node={"test-node": [Mock()]},
                        num_permutation=16,
                        num_bands=4,
                        num_rows_per_band=4,
                        union_find_parallel_num=1,
                        text_key="text",
                        tokenization=mode,
                        window_size=width,
                        lowercase=True,
                        ignore_pattern="!",
                        tokenizer_model="fixture.model",
                    )
                    self.assertCountEqual(calculator._text_shingles(text), expected)
            calculator = module.MinhashCalculator(
                hash_aggregators_by_node={"test-node": [Mock()]},
                num_permutation=16,
                num_bands=4,
                num_rows_per_band=4,
                union_find_parallel_num=1,
                text_key="text",
                tokenization="character",
                window_size=2,
                lowercase=False,
                ignore_pattern="",
            )
            self.assertCountEqual(calculator._text_shingles("A!B"), [b"A!", b"!B"])
        tokenizer.encode.assert_called_once_with("al beta gamma", out_type=str)


if __name__ == "__main__":
    unittest.main()
