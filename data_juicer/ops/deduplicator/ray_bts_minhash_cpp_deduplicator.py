import os
import shutil
import time
from copy import copy
from typing import Optional, Union
from uuid import uuid4

import numpy as np
import pyarrow as pa
import regex
from loguru import logger
from pydantic import Field, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import prepare_sentencepiece_model

from ..base_op import OPERATORS, Deduplicator
from ..common.ray_minhash_checkpoint import (
    empty_checkpoint_result,
    write_uid_checkpoint,
)
from .document_minhash_deduplicator import MAX_HASH, check_band_params, optimal_param

ray = LazyLoader("ray")

BATCH_SIZE = 2048
UID_BITMAP_BYTES = BATCH_SIZE // 8
TEXT_DECODE_BATCH_SIZE = 64
SHINGLE_BATCH_TARGET_BYTES = 8 << 20
MAX_DATA_NUM = 2**63


def define_id_generator():
    @ray.remote
    class IdGenerator:
        def __init__(self, start_id=0):
            self.next_id = start_id

        @ray.method(num_returns=2)
        def get_next_id(self, count):
            current_id = self.next_id
            self.next_id += count
            return (current_id, self.next_id)

    return IdGenerator


def define_hash_aggregator():
    @ray.remote
    class HashAggregator:
        def __init__(self, parallel_num):
            self.hash_table = [{} for _ in range(parallel_num)]
            self.duplicate_links = [[] for _ in range(parallel_num)]

        def set_hash_pairs(self, pairs, duplicate_links=()):
            for hash_table_id, hash_value, uid in pairs:
                self.hash_table[hash_table_id].setdefault(hash_value, []).append(uid)
            for uid, anchor in duplicate_links:
                partition = anchor // BATCH_SIZE % len(self.duplicate_links)
                self.duplicate_links[partition].append((uid, anchor))

        def get_hash_table(self, hash_table_id):
            table = self.hash_table[hash_table_id]
            links = self.duplicate_links[hash_table_id]
            self.hash_table[hash_table_id] = {}
            self.duplicate_links[hash_table_id] = []
            return table, links

    return HashAggregator


def define_edge_buffer():
    @ray.remote
    class EdgeBuffer:
        def __init__(self):
            self.edge_buffer = []

        def set_edges(self, edge_buffer):
            self.edge_buffer = edge_buffer

        def get_edges(self, parallel_id):
            result = self.edge_buffer[parallel_id]
            self.edge_buffer[parallel_id] = []
            return result

    return EdgeBuffer


def define_bts_union_find():
    @ray.remote
    class BTSUnionFind:
        def __init__(
            self,
            union_threshold,
            parallel_num,
            parallel_id,
            max_pending_edge_buffer_task,
            num_edge_buffer_task_returns,
            worker_node_ids,
            num_hash_aggregators,
            remote_edge_buffers_ref,
        ):
            self.union_threshold = union_threshold
            self.parallel_num = parallel_num
            self.parallel_id = parallel_id
            self.hash_table = {}
            self.parent = {}
            self.old_parent = {}
            self.remote_edge_buffers = remote_edge_buffers_ref
            self.remote_buffer = None
            self.edge_buffer = []
            self.remote_edges = [[] for _ in range(parallel_num)]
            self.max_pending_edge_buffer_task = max_pending_edge_buffer_task
            self.num_edge_buffer_task_returns = num_edge_buffer_task_returns
            self.worker_node_ids = worker_node_ids
            self.num_nodes = len(worker_node_ids)
            self.num_hash_aggregators = num_hash_aggregators

        def _merge_hash_shard(self, shard):
            table, links = shard
            for key, uids in table.items():
                self.hash_table.setdefault(key, []).extend(uids)
            for uid, anchor in links:
                self.union(uid, anchor)

        def get_hash_table(self, hash_aggregators):
            result_refs = []
            for hash_aggregator in hash_aggregators:
                if len(result_refs) > self.max_pending_edge_buffer_task:
                    ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_edge_buffer_task_returns)
                    for shard in ray.get(ready_refs):
                        self._merge_hash_shard(shard)
                    del ready_refs
                result_refs.append(hash_aggregator.get_hash_table.remote(self.parallel_id))
            for shard in ray.get(result_refs):
                self._merge_hash_shard(shard)
            key_cnt = len(self.hash_table)
            value_cnt = 0
            for value in self.hash_table.values():
                value_cnt += len(value)
                if len(value) > 1:
                    self.union_list(value)
            del self.hash_table
            return key_cnt, value_cnt

        def balanced_union_find(self):
            for x, y in self.edge_buffer:
                self.union(x, y)
            self.edge_buffer = []

            result_refs = []
            for i, remote_edge_buffer in enumerate(self.remote_edge_buffers):
                if i == self.parallel_id:
                    continue
                if len(result_refs) > self.max_pending_edge_buffer_task:
                    ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_edge_buffer_task_returns)
                    edge_list = ray.get(ready_refs)
                    for edges in edge_list:
                        for x, y in edges:
                            self.union(x, y)
                    del ready_refs
                result_refs.append(remote_edge_buffer.get_edges.remote(self.parallel_id))
            edge_list = ray.get(result_refs)
            for edges in edge_list:
                for x, y in edges:
                    self.union(x, y)
            del edge_list, result_refs
            self.rebalancing()
            return self.old_parent != self.parent

        def distribute_edge(self, u, v):
            hash_u = u // BATCH_SIZE % self.parallel_num
            hash_v = v // BATCH_SIZE % self.parallel_num
            self.remote_edges[hash_u].append((u, v))
            if hash_u != hash_v:
                self.remote_edges[hash_v].append((u, v))

        def set_edge_buffer(self):
            self.edge_buffer = self.remote_edges[self.parallel_id]
            self.remote_edges[self.parallel_id] = []
            ray.get(self.remote_edge_buffers[self.parallel_id].set_edges.remote(self.remote_edges))
            self.remote_edges = [[] for _ in range(self.parallel_num)]

        def edge_redistribution(self, hash_aggregators):
            key_cnt, value_cnt = self.get_hash_table(hash_aggregators)
            self.rebalancing()
            for u, v in self.parent.items():
                self.distribute_edge(u, v)
            self.parent = {}
            self.set_edge_buffer()
            return key_cnt, value_cnt

        def communication(self):
            del_list = []
            for u, v in self.parent.items():
                hash_u = u // BATCH_SIZE % self.parallel_num
                if self.parent[u] != self.old_parent.get(u, u) or (hash_u != self.parallel_id and v not in self.parent):
                    self.distribute_edge(u, v)
                if hash_u != self.parallel_id:
                    del_list.append(u)
            self.old_parent = self.parent.copy()
            for u in del_list:
                del self.parent[u]
            self.set_edge_buffer()

        def find(self, x):
            if x not in self.parent:
                return x
            else:
                self.parent[x] = self.find(self.parent[x])
                return self.parent[x]

        def union(self, x, y):
            px = self.find(x)
            py = self.find(y)
            if px == py:
                return
            if px > py:
                px, py = py, px
            self.parent[py] = px

        def union_list(self, x_list):
            px_list = [self.find(x) for x in x_list]
            p = min(px_list)
            for px in px_list:
                if p != px:
                    self.parent[px] = p
            return p

        def rebalancing(self):
            new_px_dict = {}
            for x in self.parent:
                hash_x = x // BATCH_SIZE % self.parallel_num
                px = self.find(x)
                key = (px, hash_x)
                if key not in new_px_dict:
                    new_px_dict[key] = x
                else:
                    new_px_dict[key] = min(new_px_dict[key], x)
            px_set = set(px for px, _ in new_px_dict)
            for px in px_set:
                hash_px = px // BATCH_SIZE % self.parallel_num
                key = (px, hash_px)
                if key not in new_px_dict:
                    new_px_dict[key] = px
                else:
                    new_px_dict[key] = min(new_px_dict[key], px)

            for x in self.parent:
                hash_x = x // BATCH_SIZE % self.parallel_num
                px = self.find(x)
                key = (px, hash_x)
                if x == new_px_dict[key]:
                    continue
                self.parent[x] = new_px_dict[key]

        def squeeze(self):
            masks = {}
            for uid in self.parent:
                bucket, slot = divmod(uid, BATCH_SIZE)
                if bucket % self.parallel_num != self.parallel_id:
                    continue
                mask = masks.get(bucket)
                if mask is None:
                    mask = masks[bucket] = bytearray(UID_BITMAP_BYTES)
                mask[slot // 8] |= 1 << (slot % 8)
            self.duplicate_masks = {bucket: bytes(mask) for bucket, mask in masks.items()}
            self.parent.clear()
            self.old_parent.clear()
            self.edge_buffer.clear()

        def get_duplicate_masks(self, buckets):
            return {bucket: self.duplicate_masks[bucket] for bucket in buckets if bucket in self.duplicate_masks}

    return BTSUnionFind


class MinhashCalculator:
    def __init__(
        self,
        hash_aggregators_by_node,
        num_permutation,
        num_bands,
        num_rows_per_band,
        union_find_parallel_num,
        text_key,
        tokenization: str = "space",
        window_size: PositiveInt = 5,
        lowercase: bool = True,
        ignore_pattern: Optional[str] = None,
        tokenizer_model: Optional[str] = None,
    ):
        node_id = ray.get_runtime_context().get_node_id()
        # A Ray worker may start after a run has captured its initial node list.
        self.hash_aggregators = hash_aggregators_by_node.get(node_id, next(iter(hash_aggregators_by_node.values())))
        # about minhash computation
        self.text_key = text_key
        self.tokenization = tokenization
        self.window_size = window_size
        self.lowercase = lowercase
        self.ignore_pattern = regex.compile(ignore_pattern) if ignore_pattern else None

        # check parameters
        if self.ignore_pattern and self.tokenization == "punctuation":
            logger.warning(
                "Be careful that tokenization with punctuations "
                "won't work if the ignore pattern includes "
                "punctuations."
            )
        self.punctuation_pattern = regex.compile(r"\p{P}")

        if self.tokenization == "sentencepiece":
            if tokenizer_model is None:
                raise ValueError("To use 'sentencepiece' tokenization, " "'tokenizer_model' is required.")
            self.tokenizer = prepare_sentencepiece_model(tokenizer_model)
        else:
            self.tokenizer = None

        from .tokenize import character_n_grams, n_grams, split_on_whitespace

        if self.tokenization == "character":
            self.shingle_func = lambda text: character_n_grams(text, self.window_size)
        elif self.tokenization == "punctuation":
            self.shingle_func = lambda text: n_grams(
                [token.encode("utf-8") for token in self.punctuation_pattern.split(text)], self.window_size, b" "
            )
        elif self.tokenization == "space":
            self.shingle_func = lambda text: n_grams(split_on_whitespace(text), self.window_size, b" ")
        elif self.tokenization == "sentencepiece":
            self.shingle_func = lambda text: n_grams(
                [token.encode("utf-8") for token in self.tokenizer.encode(text, out_type=str)], self.window_size
            )
        else:
            raise NotImplementedError(f"Unimplemented tokenization method [{self.tokenization}]")
        self.num_permutation = num_permutation
        self.num_bands = num_bands
        self.num_rows_per_band = num_rows_per_band
        # compute hash ranges and create hash tables
        self.hash_ranges = [
            (i * self.num_rows_per_band, (i + 1) * self.num_rows_per_band) for i in range(self.num_bands)
        ]

        # generate permutations
        gen = np.random.RandomState(seed=42)
        max_int64 = np.iinfo(np.int64).max
        self.perm_a, self.perm_b = np.array(
            [
                (
                    gen.randint(1, max_int64, dtype=np.uint64),
                    gen.randint(0, max_int64, dtype=np.uint64),
                )
                for _ in range(self.num_permutation)
            ],
            dtype=np.uint64,
        ).T

        self.union_find_parallel_num = union_find_parallel_num

        empty_hash_value = np.full((self.num_rows_per_band,), MAX_HASH, dtype=np.uint32)
        self.empty_hash_value = b"\x00\x00\x00\x00" + empty_hash_value.tobytes()
        self.empty_hash_table_id = int(MAX_HASH % self.union_find_parallel_num)

    def _text_shingles(self, text: str) -> list[bytes]:
        if self.lowercase:
            text = text.lower()
        if self.ignore_pattern is not None:
            text = self.ignore_pattern.sub("", text)
        return self.shingle_func(text)

    def calc_minhash(self, text_list: pa.Array, uids: list[int], thread_num: int = 4):
        from .minhash import calc_minhash_batch_c

        # Keep only candidate offsets and compare their original Arrow values.
        # Fingerprint collisions cannot join unequal texts.
        offsets_by_hash = {}
        original_uids = []
        duplicate_links = []
        tokens = []
        pairs = []
        pending_bytes = 0

        def flush_tokens():
            pairs.extend(
                calc_minhash_batch_c(
                    tokens,
                    original_uids,
                    self.perm_a,
                    self.perm_b,
                    self.empty_hash_value,
                    self.hash_ranges,
                    self.union_find_parallel_num,
                    thread_num,
                )
            )
            tokens.clear()
            original_uids.clear()

        for begin in range(0, len(text_list), TEXT_DECODE_BATCH_SIZE):
            decoded = text_list.slice(begin, TEXT_DECODE_BATCH_SIZE).to_pylist()
            for offset, text in enumerate(decoded, begin):
                uid = uids[offset]
                candidates = offsets_by_hash.setdefault(hash(text), [])
                for anchor in candidates:
                    anchor_text = decoded[anchor - begin] if anchor >= begin else text_list[anchor].as_py()
                    if text == anchor_text:
                        duplicate_links.append((uid, uids[anchor]))
                        break
                else:
                    candidates.append(offset)
                    shingles = self._text_shingles(text)
                    # Include a budget for token objects and native string entries.
                    # A large document still hashes in full in a batch of its own.
                    size = sum(map(len, shingles)) + 64 * len(shingles)
                    if tokens and pending_bytes + size > SHINGLE_BATCH_TARGET_BYTES:
                        flush_tokens()
                        pending_bytes = 0
                    original_uids.append(uid)
                    tokens.append(shingles)
                    pending_bytes += size
                    del shingles
            del decoded

        if tokens:
            flush_tokens()
        idx = np.random.randint(len(self.hash_aggregators))
        ray.get(self.hash_aggregators[idx].set_hash_pairs.remote(pairs, duplicate_links))

    def __call__(self, table: pa.Table) -> pa.Table:
        self.calc_minhash(table[self.text_key], table[HashKeys.uid].to_pylist())
        return table.select([HashKeys.uid])


class MinhashFilter:
    def __init__(
        self,
        union_find_list,
        max_pending_filter_tasks,
        num_filter_task_returns,
    ):
        self.union_find_list = union_find_list
        self.max_pending_filter_tasks = max_pending_filter_tasks
        self.num_filter_task_returns = num_filter_task_returns

    def _query_duplicate_masks(self, buckets):
        by_partition = {}
        for bucket in buckets:
            partition = bucket % len(self.union_find_list)
            by_partition.setdefault(partition, []).append(bucket)

        pending = []
        for partition, query in by_partition.items():
            if 0 < (self.max_pending_filter_tasks or 0) <= len(pending):
                ready, pending = ray.wait(
                    pending, num_returns=max(1, min(self.num_filter_task_returns or 1, len(pending)))
                )
                yield from ray.get(ready)
            union_find = self.union_find_list[partition]
            pending.append(union_find.get_duplicate_masks.remote(query))
        yield from ray.get(pending)

    def __call__(self, samples: pa.Table) -> pa.Table:
        rows = samples.drop_columns([HashKeys.uid])
        if len(samples) == 0:
            return rows

        uid_buckets, uid_slots = np.divmod(samples[HashKeys.uid].to_numpy(), BATCH_SIZE)
        unique_buckets, row_bucket_index = np.unique(uid_buckets, return_inverse=True)
        buckets = unique_buckets.tolist()
        bucket_positions = {bucket: i for i, bucket in enumerate(buckets)}
        # Index zero stands for a bucket with no duplicate UIDs.
        bitmap_indices = np.zeros(len(buckets), dtype=np.intp)
        masks = [bytes(UID_BITMAP_BYTES)]
        for response in self._query_duplicate_masks(buckets):
            for bucket, mask in response.items():
                bitmap_indices[bucket_positions[bucket]] = len(masks)
                masks.append(mask)

        if len(masks) == 1:
            return rows

        packed = np.frombuffer(b"".join(masks), dtype=np.uint8).reshape(-1, UID_BITMAP_BYTES)
        bytes_for_rows = packed[bitmap_indices[row_bucket_index], uid_slots // 8]
        is_duplicate = (bytes_for_rows >> (uid_slots % 8).astype(np.uint8)) & 1
        return rows.filter(is_duplicate == 0)


OP_NAME = "ray_bts_minhash_cpp_deduplicator"


@OPERATORS.register_module(OP_NAME)
class RayBTSMinhashCppDeduplicator(Deduplicator):
    """
    A MinHash LSH deduplicator that operates in Ray distributed mode with C++ acceleration.

    Same as ray_bts_minhash_deduplicator but with tokenization and MinHash signature
    computation implemented in C++ for improved performance.

    This operator uses the MinHash LSH technique to identify and remove near-duplicate
    samples from a dataset. It supports various tokenization methods, including space,
    punctuation, character, and sentencepiece. The Jaccard similarity threshold is used to
    determine if two samples are considered duplicates. If the Jaccard similarity of two
    samples is greater than or equal to the specified threshold, one of the samples is
    filtered out. The operator computes the MinHash values for each sample and uses a union-
    find algorithm to group similar samples. The key metric, Jaccard similarity, is computed
    based on the shingling of the text.
    """

    # TODO: Set a more reasonable value
    EMPTY_HASH_VALUE = "EMPTY"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")

    def __init__(
        self,
        tokenization: str = "space",
        window_size: PositiveInt = 5,
        lowercase: bool = True,
        ignore_pattern: Optional[str] = None,
        tokenizer_model: Optional[str] = None,
        num_permutations: PositiveInt = 256,
        jaccard_threshold: Annotated[float, Field(ge=0, le=1)] = 0.7,
        num_bands: Optional[PositiveInt] = None,
        num_rows_per_band: Optional[PositiveInt] = None,
        union_find_parallel_num: Union[int, str] = "auto",
        union_threshold: Optional[int] = 256,
        max_pending_edge_buffer_task: Optional[int] = 20,
        num_edge_buffer_task_returns: Optional[int] = 10,
        max_pending_filter_tasks: Optional[int] = 20,
        num_filter_task_returns: Optional[int] = 10,
        merge_batch_size: Optional[int] = 1000,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param tokenization: tokenization method for sample texts. It
            should be one of [space, punctuation, character,
            sentencepiece]. For English-like languages, we recommend
            to use 'space', for Chinese-like languages, we recommend
            to use 'character', and for multiple languages, we recommend
            to use 'sentencepiece'. If using 'sentencepiece', please
            provided the model path in the 'tokenizer_model' field.
        :param window_size: window size of shingling
        :param lowercase: whether to convert text to lower case first
        :param ignore_pattern: whether to ignore sub-strings with
            specific pattern when computing minhash
        :param num_permutations: number of permutations in minhash
            computing
        :param jaccard_threshold: the min jaccard similarity threshold
            in near-duplicate detection. When the jaccard similarity of
            two sample texts is >= this threshold, they are regarded as
            similar samples and this op will only keep one of them after
            deduplication
        :param num_bands: number of bands in LSH. Default it's None, and
            it will be determined by an optimal params computation
            algorithm by minimize the weighted sum of probs of False
            Positives and False Negatives
        :param num_rows_per_band: number of rows in each band in LSH.
            Default it's None, and it will be determined by an optimal
            params computation algorithm
        :param tokenizer_model: path for the sentencepiece model, used for
            sentencepiece tokenization.
        """
        super().__init__(*args, **kwargs)
        # about minhash computation
        self.tokenization = tokenization
        self.window_size = window_size
        self.lowercase = lowercase
        self.ignore_pattern = ignore_pattern
        self.tokenizer_model = tokenizer_model

        # about deduplication
        self.num_permutation = num_permutations
        self.jaccard_threshold = jaccard_threshold
        self.num_bands = num_bands
        self.num_rows_per_band = num_rows_per_band

        # initialize deduplication parameters
        # check number of bands and rows
        if self.num_bands is None or self.num_rows_per_band is None:
            self.num_bands, self.num_rows_per_band = optimal_param(
                self.jaccard_threshold,
                self.num_permutation,
            )
        check_band_params(self.num_bands, self.num_rows_per_band, self.num_permutation)

        self.union_find_parallel_num = union_find_parallel_num
        self.union_threshold = union_threshold
        self.max_pending_edge_buffer_task = max_pending_edge_buffer_task
        self.num_edge_buffer_task_returns = num_edge_buffer_task_returns
        self.max_pending_filter_tasks = max_pending_filter_tasks
        self.num_filter_task_returns = num_filter_task_returns
        self.merge_batch_size = merge_batch_size

    def _initialize_run(self):
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        workers = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0)]
        if not workers:
            raise RuntimeError("Ray BTS MinHash requires at least one live CPU worker node")
        worker_node_ids = [node["NodeID"] for node in workers]
        num_nodes = len(worker_node_ids)
        cpu_num = int(ray.cluster_resources().get("CPU", 1))
        if self.union_find_parallel_num == "auto":
            self.union_find_parallel_num = max(1, cpu_num // 2)
        else:
            self.union_find_parallel_num = int(self.union_find_parallel_num)

        self.merge_batch_size = min(self.merge_batch_size, self.union_find_parallel_num)
        self.min_hash_concurrency = max(1, cpu_num - 4 * num_nodes)
        self.filter_concurrency = max(1, int(cpu_num * 0.75))
        scheduling = {
            node_id: NodeAffinitySchedulingStrategy(node_id=node_id, soft=False) for node_id in worker_node_ids
        }

        num_ids_per_node = MAX_DATA_NUM // num_nodes
        id_generator_cls = define_id_generator()
        self.id_generators = {
            node_id: id_generator_cls.options(scheduling_strategy=scheduling[node_id]).remote(num_ids_per_node * i)
            for i, node_id in enumerate(worker_node_ids)
        }

        aggregators_per_node = int(np.ceil(cpu_num / num_nodes * 0.2))
        hash_aggregator_cls = define_hash_aggregator()
        self.hash_aggregators_by_node = {
            node_id: [
                hash_aggregator_cls.options(scheduling_strategy=scheduling[node_id]).remote(
                    self.union_find_parallel_num
                )
                for _ in range(aggregators_per_node)
            ]
            for node_id in worker_node_ids
        }
        self.hash_aggregators = [
            actor for aggregators in self.hash_aggregators_by_node.values() for actor in aggregators
        ]

        edge_buffer_cls = define_edge_buffer()
        edge_buffers = [
            edge_buffer_cls.options(scheduling_strategy=scheduling[worker_node_ids[i % num_nodes]]).remote()
            for i in range(self.union_find_parallel_num)
        ]
        remote_edge_buffers_ref = ray.put(edge_buffers)
        union_find_cls = define_bts_union_find()
        self.union_find_list = [
            union_find_cls.options(scheduling_strategy=scheduling[worker_node_ids[i % num_nodes]]).remote(
                self.union_threshold,
                self.union_find_parallel_num,
                i,
                self.max_pending_edge_buffer_task,
                self.num_edge_buffer_task_returns,
                worker_node_ids,
                len(self.hash_aggregators),
                remote_edge_buffers_ref,
            )
            for i in range(self.union_find_parallel_num)
        ]
        logger.info(f"Using {num_nodes} Ray nodes and {self.union_find_parallel_num} union-find partitions")

    def merge_op_batch(self, object_refs):
        results = []
        while object_refs:
            ready_refs, object_refs = ray.wait(object_refs, num_returns=min(self.merge_batch_size, len(object_refs)))
            results.extend(ray.get(ready_refs))
        return results

    def merge(self):
        hash_aggregators_ref = ray.put(self.hash_aggregators)
        result = self.merge_op_batch(
            [union_find.edge_redistribution.remote(hash_aggregators_ref) for union_find in self.union_find_list]
        )
        logger.info("start merge loop")
        key_cnt = sum(r[0] for r in result)
        value_cnt = sum(r[1] for r in result)
        logger.info(f"key_cnt = {key_cnt}, value_cnt = {value_cnt}")
        idx = 0
        while any(
            self.merge_op_batch([union_find.balanced_union_find.remote() for union_find in self.union_find_list])
        ):
            logger.info(f"loop {idx} start")
            self.merge_op_batch([union_find.communication.remote() for union_find in self.union_find_list])
            logger.info(f"loop {idx} finished")
            idx += 1
        self.merge_op_batch([union_find.squeeze.remote() for union_find in self.union_find_list])
        logger.info("merge finished")

    def run(self, dataset, **kwargs):
        # The lazy filter must retain the actors and checkpoint for this input.
        tmp_dir = os.path.join(self.work_dir, ".tmp", ray.get_runtime_context().get_job_id(), uuid4().hex)
        try:
            return copy(self)._run(dataset, tmp_dir)
        except BaseException:
            # A failed run never returns a lazy result that uses this checkpoint.
            try:
                shutil.rmtree(tmp_dir)
            except FileNotFoundError:
                pass
            except OSError as error:
                logger.warning("Could not remove failed MinHash checkpoint {} ({})", tmp_dir, error)
            raise

    def _run(self, dataset, tmp_dir):
        self._initialize_run()
        start_time = time.time()
        id_generators = self.id_generators

        def assign_uid(table: pa.Table) -> pa.Table:
            node_id = ray.get_runtime_context().get_node_id()
            generator = id_generators.get(node_id, next(iter(id_generators.values())))
            first, end = ray.get(generator.get_next_id.remote(len(table)))
            return table.append_column(HashKeys.uid, pa.array(range(first, end), type=pa.int64()))

        # Hash tasks can replay after sending bands. Commit their UIDs before
        # submitting any bands so a retry adds the same edges.
        error_budget = dataset.context.max_errored_blocks
        if error_budget != 0:
            # Let upstream transforms finish under their configured error budget.
            dataset = dataset.materialize()
        assigned = dataset.map_batches(assign_uid, batch_format="pyarrow", zero_copy_batch=True)
        if error_budget != 0:
            # Ray transformations share a context. Isolate the new UID plan
            # before making its map and write strict, including concurrent uses of the input.
            assigned = ray.data.Dataset.copy(assigned, _deep_copy=True)
            assigned.context.max_errored_blocks = 0

        committed_count = write_uid_checkpoint(assigned, tmp_dir, ray_remote_args={"num_cpus": 0.25})
        if committed_count == 0:
            return empty_checkpoint_result(dataset, error_budget)
        del assigned, dataset  # The checkpoint now owns the rows.
        # Hash and filter the same checkpoint listing even if its directory changes.
        checkpoint = ray.data.read_parquet(tmp_dir, file_extensions=["parquet"])
        # Fresh Parquet reads inherit the process default rather than the input dataset's budget.
        checkpoint.context.max_errored_blocks = error_budget
        committed_rows = checkpoint.select_columns([self.text_key, HashKeys.uid])
        hashed_rows = committed_rows.map_batches(
            MinhashCalculator,
            batch_format="pyarrow",
            zero_copy_batch=True,
            compute=ray.data.ActorPoolStrategy(
                size=self.min_hash_concurrency,
                max_tasks_in_flight_per_actor=2,
            ),
            fn_constructor_kwargs={
                "hash_aggregators_by_node": self.hash_aggregators_by_node,
                "num_permutation": self.num_permutation,
                "num_bands": self.num_bands,
                "num_rows_per_band": self.num_rows_per_band,
                "union_find_parallel_num": self.union_find_parallel_num,
                "text_key": self.text_key,
                "tokenization": self.tokenization,
                "window_size": self.window_size,
                "lowercase": self.lowercase,
                "ignore_pattern": self.ignore_pattern,
                "tokenizer_model": self.tokenizer_model,
            },
        )
        # Consume all hash tasks without retaining their UID-only output blocks.
        hashed_count = hashed_rows.count()
        # A tolerant hash stage can skip an input block. Compare against the
        # completed write, since a missing file can also shorten the scan.
        if hashed_count != committed_count:
            raise RuntimeError(f"Native MinHash hashed {hashed_count} of {committed_count} committed rows")
        end_time = time.time()
        logger.info(f"MinHash time = {end_time - start_time}")

        start_time = time.time()
        self.merge()
        end_time = time.time()
        logger.info(f"merge time = {end_time - start_time}")
        checkpoint.context.max_errored_blocks = 0
        filter_rows = MinhashFilter(
            self.union_find_list,
            self.max_pending_filter_tasks,
            self.num_filter_task_returns,
        )
        filtered = checkpoint.map_batches(
            filter_rows.__call__,
            batch_format="pyarrow",
            zero_copy_batch=True,
            compute=ray.data.TaskPoolStrategy(size=self.filter_concurrency),
        )
        if error_budget != 0:
            # Ray applies its error budget to the whole lazy plan. Finish the
            # committed reads and filter before restoring it for later stages.
            filtered = filtered.materialize()
            filtered.context.max_errored_blocks = error_budget
        return filtered
