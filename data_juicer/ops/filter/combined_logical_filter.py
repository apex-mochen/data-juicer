"""Compose keep predicates with independent per-operand statistics."""

from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np

from data_juicer.utils.common_utils import check_op_method_param
from data_juicer.utils.constant import Fields

from ..base_op import OPERATORS, TAGGING_OPS, Filter
from ..load import load_ops

OP_NAME = "combined_logical_filter"
KEEP_STAT = "combined_logical_filter_keep"


@OPERATORS.register_module(OP_NAME)
class CombinedLogicalFilter(Filter):
    """Keep rows whose configured filter predicates all pass or any pass."""

    _batched_op = True

    def __init__(self, filter_ops: Optional[List[Dict[str, Any]]] = None, logical_op: str = "and", *args, **kwargs):
        """
        :param filter_ops: A nonempty list of filter operator configurations.
        :param logical_op: Combine keep predicates with "and" or "or".
        """
        if not filter_ops:
            raise ValueError("filter_ops cannot be empty")
        configs = []
        for config in filter_ops:
            if not isinstance(config, dict) or len(config) != 1:
                raise ValueError("each filter_ops entry must specify exactly one filter")
            ((name, options),) = config.items()
            if options is not None and not isinstance(options, dict):
                raise ValueError(f"filter options for {name!r} must be a mapping")
            configs.append({name: options or {}})
        self.logical_op = logical_op.lower()
        if self.logical_op not in {"and", "or"}:
            raise ValueError(f"logical_op must be 'and' or 'or', got {logical_op!r}")
        self.filter_ops = load_ops(configs)
        if any(not isinstance(op, Filter) for op in self.filter_ops):
            raise ValueError("filter_ops must only contain filters")
        if any(op.accelerator == "cuda" for op in self.filter_ops) and kwargs.get("accelerator") is None:
            kwargs["accelerator"] = "cuda"
        super().__init__(*args, **kwargs)

    def compute_stats_batched(self, samples, rank=None):
        from data_juicer.core.data.dj_dataset import NestedQueryDict

        # Materialize a LazyBatch once. Every operand sees the same inputs;
        # its private mutable stats and tags are discarded after voting.
        batch = NestedQueryDict(dict(samples))
        stats = batch[Fields.stats]
        use_and = self.logical_op == "and"
        keep = np.full(len(stats), use_and, dtype=bool)
        combine = np.logical_and if use_and else np.logical_or
        for op in self.filter_ops:
            operand = NestedQueryDict(batch)
            operand[Fields.stats] = [deepcopy(row or {}) for row in stats]
            if Fields.meta in batch:
                operand[Fields.meta] = [deepcopy(row or {}) for row in batch[Fields.meta]]
            elif op._name in TAGGING_OPS.modules:
                operand[Fields.meta] = [{} for _ in stats]
            votes = self._evaluate(op, operand, rank)
            if votes.shape != keep.shape:
                raise ValueError(f"Filter {op._name} returned mask shape {votes.shape}, expected {keep.shape}")
            combine(keep, votes, out=keep)

        batch[Fields.stats] = [{**(row or {}), KEEP_STAT: decision} for row, decision in zip(stats, keep.tolist())]
        return batch

    @staticmethod
    def _evaluate(op, operand, rank):
        from data_juicer.core.data.dj_dataset import NestedQueryDict

        def call(method, data):
            if rank is not None and op.accelerator == "cuda" and check_op_method_param(method, "rank"):
                return method(data, rank=rank)
            return method(data)

        if op.is_batched_op():
            calculated = call(op.compute_stats_batched, operand)
            return np.asarray(list(call(op.process_batched, calculated)), dtype=bool)

        decisions = []
        for index in range(len(operand[Fields.stats])):
            row = NestedQueryDict({key: values[index] for key, values in operand.items()})
            decisions.append(call(op.process_single, call(op.compute_stats_single, row)))
        return np.asarray(decisions, dtype=bool)

    def process_batched(self, samples):
        return [row[KEEP_STAT] for row in samples[Fields.stats]]

    def compute_stats_single(self, sample, rank=None):
        batch = self.compute_stats_batched({key: [value] for key, value in sample.items()}, rank=rank)
        return {key: values[0] for key, values in batch.items()}

    def process_single(self, sample):
        return sample[Fields.stats][KEEP_STAT]
