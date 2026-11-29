import gzip
import hashlib
import heapq
import io
import json
import logging
import math
import os
import re
import sys
import tempfile
import unicodedata
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from filelock import FileLock, Timeout

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.contamination_provenance import (
    contamination_provenance_key,
    contamination_reference_key,
    contamination_reference_provenance,
    contamination_score_provenance,
)
from data_juicer.utils.fingerprint_utils import generate_fingerprint
from data_juicer.utils.ray_utils import is_ray_mode

from ..base_op import (
    DEFAULT_BATCH_SIZE,
    OPERATORS,
    Filter,
    catch_map_single_exception,
    convert_arrow_to_python,
)

logger = logging.getLogger(__name__)

OP_NAME = "benchmark_contamination_filter"
INDEX_CACHE_VERSION = 1
SUITE_CACHE_VERSION = 1
INDEX_CACHE_LOCK_TIMEOUT = 300
INDEX_DTYPE = np.dtype("<u8")
# Bound exact-text reuse when several suites share reference records.
INDEX_SEEN_TEXTS = 65536
INDEX_SEEN_TEXT_BYTES = 32 * 1024 * 1024
SUITE_MASK_BITS = 64
MAX_BATCH_HASHES = 65536
SCORE_ROW_POSITION = "__dj__contamination_row_position__"
HASH_LOOKUP_PREFIX_EDGES = np.arange(1, 64, dtype=np.uint64) << np.uint64(58)
MIN_PARTITIONED_INDEX_HASHES = 1 << 18
MIN_PARTITIONED_QUERY_HASHES = 1 << 14
NGRAM_HASH_BLOCK_SIZE = 4096
MIN_SHARED_INDEX_BYTES = 32 * 1024 * 1024
MIN_SHARED_INDEX_WORKERS = 4


class _MappedSuiteScorer:
    """Open the run's read-only reference indexes on first use in each worker."""

    def __init__(self, state, path, blocks, method):
        self.state = state
        self.path = path
        self.blocks = blocks
        self.method = method
        self._worker = None

    def __call__(self, *args, **kwargs):
        if self._worker is None:
            mapped = np.memmap(self.path, dtype=np.uint8, mode="r")
            worker = object.__new__(BenchmarkContaminationFilter)
            worker.__dict__.update(self.state)
            worker._suite_blocks = []
            for names, count, index_dtype, mask_dtype, offset in self.blocks:
                hashes = np.ndarray(count, dtype=index_dtype, buffer=mapped, offset=offset)
                masks = None
                if mask_dtype is not None:
                    masks = np.ndarray(count, dtype=mask_dtype, buffer=mapped, offset=offset + hashes.nbytes)
                worker._suite_blocks.append((names, hashes, masks))
            worker.compute_stats = catch_map_single_exception(
                worker.compute_stats_single, skip_op_error=worker.skip_op_error, op_name=worker._name
            )
            self._worker = worker
        return getattr(self._worker, self.method)(*args, **kwargs)

    def close(self):
        # A cached map may run only one missing shard in the parent process.
        if self._worker is not None:
            self._worker._suite_blocks.clear()
            self._worker = None


@OPERATORS.register_module(OP_NAME)
class BenchmarkContaminationFilter(Filter):
    """Filter out samples that are contaminated by a benchmark corpus.

    Train-test contamination happens when a training corpus accidentally
    contains text that also appears in an evaluation set. Models that
    memorize such samples report inflated benchmark scores. This operator
    detects the overlap by matching n-grams between every sample and a
    reference benchmark file, and drops the samples whose overlap ratio
    exceeds a configurable threshold.

    Unlike the deduplication operators, which compare a corpus against
    itself, this operator compares a corpus against an external reference
    file, so it can be used as the last step before fine-tuning or as an
    audit tool for an existing dataset.

    The reference benchmark is read once when the operator is created and
    is stored as a sorted array of 64-bit n-gram hashes, which keeps the
    memory footprint small enough to be shared by many worker processes.
    """

    # _suite_signature already covers each suite's effective index and score settings.
    _NON_FINGERPRINT_ATTRS = Filter._NON_FINGERPRINT_ATTRS | {"trace_order", "_suite_blocks"}

    def __init__(
        self,
        benchmark_path: str = None,
        benchmark_text_key: str = "text",
        ngram_size: int = 13,
        tokenization: str = "char",
        lowercase: bool = True,
        normalize_whitespace: bool = True,
        threshold: float = 0.0,
        contamination_ratio_key: str = StatsKeys.contamination_ratio,
        contamination_ngram_count_key: str = StatsKeys.contamination_ngram_count,
        *args,
        index_cache_dir: str = None,
        trace_order: str = "input",
        record_score_provenance: bool = False,
        deduplicate_reference_texts: bool = False,
        benchmark_suites: dict[str, str] = None,
        contamination_breakdown_key: str = "contamination_breakdown",
        record_reference_provenance: bool = False,
        **kwargs,
    ):
        """
        Initialization method.

        :param benchmark_path: path to the benchmark file used as the
            reference. Supported formats are ``.jsonl``, ``.json`` and
            ``.txt`` (optionally gzipped, e.g. ``.jsonl.gz``). A ``.txt``
            file is read as one document per line. This argument is
            required in practice; when it is left empty the operator logs
            a warning and keeps every sample, so that config validation
            and ``--help`` keep working.
        :param benchmark_text_key: the field of each benchmark record that
            holds the text to match against. Records of a ``.jsonl`` or
            ``.json`` file must be dicts that contain this field.
        :param ngram_size: the size of the n-grams used for matching. 13
            is the value commonly used for decontamination in the
            literature; smaller values increase recall but also flag
            samples that merely share common phrasing.
        :param tokenization: ``'char'`` to build n-grams over characters,
            which works for languages without word delimiters such as
            Chinese, or ``'word'`` to build them over whitespace
            separated tokens.
        :param lowercase: whether to lowercase the text before matching.
        :param normalize_whitespace: whether to collapse consecutive
            whitespace characters into a single space and strip the
            ends of the text.
        :param threshold: samples whose contamination ratio is greater
            than this value are filtered out. The ratio is the number of
            distinct n-grams of the sample that also occur in the
            benchmark divided by the number of distinct n-grams of the
            sample. The default of ``0.0`` drops any sample with a single
            matching n-gram, which is the right behaviour when the corpus
            and the benchmark come from different domains, e.g. a web
            crawl checked against a math benchmark. When both sides are
            from the same domain, template generated data shares short
            phrasing even without any real leak: on GSM8K, clean training
            items reach a median ratio of 0.09 with ``ngram_size=13``, so
            a threshold around 0.2~0.3 keeps the precision above 0.9
            while still catching near duplicates.
        :param contamination_ratio_key: the stats field that stores the
            overlap ratio and that this operator reads back. Give each
            benchmark its own field name when several contamination
            filters run in one recipe: the base filter reuses an
            existing stats field, so with the default name a second
            filter would silently skip its own computation and keep a
            sample contaminated against its benchmark.
        :param contamination_ngram_count_key: the stats field that
            stores the number of matching n-grams.
        :param index_cache_dir: optional local directory for reusing reference
            indexes and merged suite blocks across runs. Cache keys include
            the reference contents and indexing settings. Concurrent jobs share an index build per
            cache key. Set to None to disable the cache. Entries can be
            removed between runs to reclaim disk space.
        :param trace_order: order of rejected rows in the standalone trace.
            ``input`` records rows in input order. ``highest_overlap`` ranks
            rows by descending contamination ratio, then by matching n-gram
            count and input order. Both respect the configured trace limit.
        :param record_score_provenance: recompute scores from the current text
            and record a digest of the effective reference index and scoring
            settings alongside them. Useful when merging independently scored
            shards into a shared review queue.
        :param deduplicate_reference_texts: skip repeated normalized reference
            texts before generating n-grams. Enable for references with substantial
            repetition. Uses a bounded set during index construction and preserves
            the resulting index and scores. Defaults to False.
        :param benchmark_suites: optional mapping of suite names to reference
            file paths. Mutually exclusive with benchmark_path. Each suite is
            scored separately, using the same benchmark_text_key and
            normalization settings. A row is dropped if any suite exceeds
            threshold. The aggregate stats are the maximum ratio and hit
            count across suites. Multi-suite scoring defaults to batched
            execution when row-level error skipping is disabled. The standalone
            scorer retries row-local errors individually when skip_op_error is
            enabled. Batch-level errors still trigger a row-by-row retry.
            An explicit batch_mode setting overrides these defaults.
        :param contamination_breakdown_key: stats field for per-suite scores
            and fingerprints of the scoring configuration and normalized
            input text in multi-suite mode.
        :param record_reference_provenance: record a digest of one reference
            file and evidence settings. Implies record_score_provenance.
        :param args: extra args
        :param kwargs: extra args
        """
        # The standalone stats map can batch separately from the scalar
        # row-tolerant filter and tracer.
        if benchmark_suites is not None and kwargs.get("batch_mode") is None and not kwargs.get("skip_op_error"):
            kwargs["batch_mode"] = True
        super().__init__(*args, **kwargs)
        if tokenization not in ("char", "word"):
            raise ValueError(f'tokenization must be "char" or "word", got {tokenization!r}')
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be a positive integer, got {ngram_size}")
        if threshold < 0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")
        if trace_order not in ("input", "highest_overlap"):
            raise ValueError(f"trace_order must be 'input' or 'highest_overlap', got {trace_order!r}")
        if trace_order == "highest_overlap" and is_ray_mode():
            raise ValueError("trace_order='highest_overlap' is supported by the standalone executor")

        self.benchmark_path = benchmark_path
        self.benchmark_text_key = benchmark_text_key
        self.ngram_size = ngram_size
        self.tokenization = tokenization
        self.lowercase = lowercase
        self.normalize_whitespace = normalize_whitespace
        self.threshold = threshold
        self.deduplicate_reference_texts = deduplicate_reference_texts
        self.contamination_ratio_key = contamination_ratio_key
        self.contamination_ngram_count_key = contamination_ngram_count_key
        self.index_cache_dir = Path(index_cache_dir) if index_cache_dir else None
        self.trace_order = trace_order
        self._provenance_key = contamination_provenance_key(contamination_ratio_key)
        self._reference_key = contamination_reference_key(contamination_ratio_key)
        self.contamination_breakdown_key = contamination_breakdown_key
        self._score_provenance = None
        self._reference_provenance = None
        if record_reference_provenance:
            if not benchmark_path or benchmark_suites is not None:
                raise ValueError("record_reference_provenance requires a single benchmark_path")
            if self._reference_key == contamination_ngram_count_key:
                raise ValueError("contamination_ngram_count_key conflicts with the reference provenance field")
            record_score_provenance = True
        if record_score_provenance and self._provenance_key in (
            contamination_ngram_count_key,
            contamination_breakdown_key if benchmark_suites is not None else None,
        ):
            raise ValueError("contamination stats keys conflict with the score provenance field")

        if benchmark_suites is None:
            self._suite_blocks = None
            if record_reference_provenance:
                reference_stat = os.stat(benchmark_path)
                self._reference_provenance = contamination_reference_provenance(
                    benchmark_path,
                    text_key=self.text_key,
                    reference_text_key=benchmark_text_key,
                    ngram_size=ngram_size,
                    tokenization=tokenization,
                    lowercase=lowercase,
                    normalize_whitespace=normalize_whitespace,
                )
            self._index = self._build_index(benchmark_path)
            if record_reference_provenance:
                current = os.stat(benchmark_path)
                if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
                    reference_stat.st_dev,
                    reference_stat.st_ino,
                    reference_stat.st_size,
                    reference_stat.st_mtime_ns,
                ):
                    raise ValueError("benchmark file changed while building the reference index")
            if record_score_provenance:
                self._score_provenance = contamination_score_provenance(
                    self._index,
                    {
                        "text_key": self.text_key,
                        "benchmark_text_key": self.benchmark_text_key,
                        "ratio_key": self.contamination_ratio_key,
                        "count_key": self.contamination_ngram_count_key,
                        "ngram_size": self.ngram_size,
                        "tokenization": self.tokenization,
                        "lowercase": self.lowercase,
                        "normalize_whitespace": self.normalize_whitespace,
                        "unicode_version": unicodedata.unidata_version,
                    },
                )
        else:
            if benchmark_path:
                raise ValueError("benchmark_path and benchmark_suites are mutually exclusive")
            if (
                not isinstance(benchmark_suites, dict)
                or not benchmark_suites
                or not all(
                    isinstance(name, str) and name.strip() and isinstance(path, str) and path.strip()
                    for name, path in benchmark_suites.items()
                )
            ):
                raise ValueError("benchmark_suites must map nonempty suite names to nonempty file paths")
            if len({contamination_ratio_key, contamination_ngram_count_key, contamination_breakdown_key}) != 3:
                raise ValueError("multi-suite contamination stats keys must be distinct")
            suites = self._build_suite_indexes(benchmark_suites)
            self._suite_signature = self._scoring_signature(suites)
            if record_score_provenance:
                self._score_provenance = self._suite_signature
            self._suite_blocks = [
                self._load_suite_block(suites[start : start + SUITE_MASK_BITS], start)
                for start in range(0, len(suites), SUITE_MASK_BITS)
            ]

    def _scoring_signature(self, suites):
        """Identify the effective scoring configuration and reference indexes."""
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                [
                    "distinct-benchmark-suite-ngram-overlap-v1",
                    self.text_key,
                    self.benchmark_text_key,
                    self.contamination_ratio_key,
                    self.contamination_ngram_count_key,
                    self.contamination_breakdown_key,
                    unicodedata.unidata_version,
                    self.ngram_size,
                    self.tokenization,
                    self.lowercase,
                    self.normalize_whitespace,
                ]
            ).encode("utf-8")
        )
        for name, index in suites:
            digest.update(json.dumps([name, index.size]).encode("utf-8"))
            digest.update(index.astype("<u8", copy=False))
        return digest.hexdigest()

    @staticmethod
    def _merge_suite_indexes(suites):
        """Store one sorted hash array and one membership mask per hash."""
        names, indexes = zip(*suites)
        if len(indexes) == 1:
            return names, indexes[0], None
        combined = np.concatenate(indexes)
        # Use the smallest integer type that fits this block's membership bits.
        mask_dtype = np.min_scalar_type((1 << len(indexes)) - 1)
        if not combined.size:
            return names, combined, np.empty(0, dtype=mask_dtype)

        # Keep the suite bits attached to their hashes during the merge. Stable
        # indirect sorting can exploit the pre-sorted arrays in the input.
        order = np.argsort(combined, kind="stable")
        combined = combined[order]
        membership = np.empty(combined.size, dtype=mask_dtype)
        offset = 0
        for bit, index in enumerate(indexes):
            end = offset + index.size
            membership[offset:end] = 1 << bit
            offset = end
        membership = membership[order]
        del order

        starts = np.empty(combined.size, dtype=np.bool_)
        starts[0] = True
        np.not_equal(combined[1:], combined[:-1], out=starts[1:])
        if not starts.all():
            membership = np.bitwise_or.reduceat(membership, np.flatnonzero(starts))
            combined = combined[starts]
        logger.info("%s merged %d suites into %d distinct n-grams", OP_NAME, len(names), combined.size)
        return names, combined, membership

    def _load_suite_block(self, suites, start):
        if self.index_cache_dir is None or len(suites) == 1:
            return self._merge_suite_indexes(suites)
        path = self.index_cache_dir / f"benchmark-suite-v{SUITE_CACHE_VERSION}-{self._suite_signature}-{start}.bin"
        mask_dtype = np.min_scalar_type((1 << len(suites)) - 1).newbyteorder("<")
        itemsize = INDEX_DTYPE.itemsize + mask_dtype.itemsize
        payload = self._read_cached_payload(path, itemsize)
        if payload is None:
            lease = self._acquire_index_lock(path)
            if lease is None:
                return self._merge_suite_indexes(suites)
            with lease:
                payload = self._read_cached_payload(path, itemsize)
                if payload is None:
                    names, hashes, masks = self._merge_suite_indexes(suites)
                    self._write_cached_payload(
                        path, hashes.astype(INDEX_DTYPE, copy=False), masks.astype(mask_dtype, copy=False)
                    )
                    return names, hashes, masks
        # Both arrays are stored contiguously so binary search can use the hash buffer directly.
        count = len(payload) // itemsize
        names = tuple(name for name, _ in suites)
        hashes = np.frombuffer(payload, dtype=INDEX_DTYPE, count=count)
        masks = np.frombuffer(payload, dtype=mask_dtype, offset=count * INDEX_DTYPE.itemsize)
        return names, hashes, masks

    # ---------------------------------------------------------------- #
    # index construction
    # ---------------------------------------------------------------- #
    def _build_suite_indexes(self, paths):
        names = sorted(paths)
        if self.index_cache_dir is None or len(names) == 1:
            return [(name, self._build_index(paths[name])) for name in names]

        # Scoring jobs that share a cold cache can build different references
        # at the same time. No job holds a lock while waiting for another one.
        indexes = {}
        pending = []
        for name in names:
            index = self._build_index(paths[name], wait_for_cache=False)
            if index is None:
                pending.append(name)
            else:
                indexes[name] = index
        for name in pending:
            indexes[name] = self._build_index(paths[name])
        return [(name, indexes[name]) for name in names]

    def _build_index(self, benchmark_path, *, wait_for_cache=True):
        """Read the benchmark file and build the sorted n-gram hash index."""
        empty = np.empty(0, dtype=np.uint64)
        if not benchmark_path:
            logger.warning(
                "benchmark_path is empty, %s will keep every sample. "
                "Set benchmark_path to the evaluation set to enable "
                "contamination detection.",
                OP_NAME,
            )
            return empty
        if not os.path.exists(benchmark_path):
            raise ValueError(f"benchmark file {benchmark_path!r} does not exist")

        lower_path = str(benchmark_path).lower()
        compressed = lower_path.endswith(".gz")
        plain_path = lower_path.removesuffix(".gz")
        suffix = next(
            (ext for ext in (".jsonl", ".json", ".txt") if plain_path.endswith(ext)),
            None,
        )
        if suffix is None:
            raise ValueError(
                f"unsupported benchmark file format: {benchmark_path!r}. Supported "
                "formats are .jsonl, .json and .txt, optionally gzipped."
            )

        # Hash then parse the same open file even if its path is replaced.
        with open(benchmark_path, "rb") as source:
            lease = None
            cache_path = None
            if self.index_cache_dir is not None:
                original = os.fstat(source.fileno())
                cache_path = self._index_cache_path(source, suffix, compressed)
                cached = self._read_cached_index(cache_path)
                if cached is not None:
                    self._check_reference_version(source, original, benchmark_path)
                    return cached
                try:
                    lease = self._acquire_index_lock(cache_path, wait=wait_for_cache)
                except Timeout:
                    return None

            with lease if lease is not None else nullcontext():
                # A different process may have published the index while this one waited.
                if lease is not None:
                    cached = self._read_cached_index(cache_path)
                    if cached is not None:
                        self._check_reference_version(source, original, benchmark_path)
                        return cached
                if cache_path is not None:
                    source.seek(0)

                reader = gzip.GzipFile(fileobj=source) if compressed else source
                with io.TextIOWrapper(reader, encoding="utf-8") as text_stream:
                    index = self._index_texts(text_stream, suffix, benchmark_path)
                    if cache_path is not None:
                        self._check_reference_version(source, original, benchmark_path)
                    if lease is not None:
                        self._write_cached_payload(cache_path, index.astype(INDEX_DTYPE, copy=False))
                return index

    def _index_cache_path(self, source, suffix, compressed):
        settings = [
            INDEX_CACHE_VERSION,
            unicodedata.unidata_version,
            suffix,
            compressed,
            self.benchmark_text_key,
            self.ngram_size,
            self.tokenization,
            self.lowercase,
            self.normalize_whitespace,
        ]
        digest = hashlib.sha256(json.dumps(settings).encode("utf-8"))
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        return self.index_cache_dir / f"benchmark-ngram-{digest.hexdigest()}.bin"

    @staticmethod
    def _check_reference_version(source, original, benchmark_path):
        current = os.fstat(source.fileno())
        if (current.st_size, current.st_mtime_ns) != (
            original.st_size,
            original.st_mtime_ns,
        ):
            raise ValueError(f"benchmark file {benchmark_path!r} changed while being read")

    @staticmethod
    def _acquire_index_lock(path, *, wait=True):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            timeout = INDEX_CACHE_LOCK_TIMEOUT if wait else 0
            return FileLock(str(path.with_suffix(".lock"))).acquire(timeout=timeout)
        except (OSError, Timeout) as exc:
            if not wait and isinstance(exc, Timeout):
                raise
            logger.warning("could not lock benchmark index cache %s: %s", path, exc)
            return None

    @staticmethod
    def _read_cached_index(path):
        payload = BenchmarkContaminationFilter._read_cached_payload(path, INDEX_DTYPE.itemsize)
        return np.frombuffer(payload, dtype=INDEX_DTYPE) if payload is not None else None

    @staticmethod
    def _read_cached_payload(path, itemsize):
        try:
            entry = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("could not read benchmark index cache %s: %s", path, exc)
            return None

        checksum_length = hashlib.sha256().digest_size
        payload = memoryview(entry)[checksum_length:]
        checksum = hashlib.sha256(path.name.encode("ascii"))
        checksum.update(payload)
        if len(payload) % itemsize or entry[:checksum_length] != checksum.digest():
            logger.warning("rebuilding invalid benchmark index cache %s", path)
            return None
        return payload

    @staticmethod
    def _write_cached_payload(path, *arrays):
        checksum = hashlib.sha256(path.name.encode("ascii"))
        for array in arrays:
            checksum.update(array)
        temp_path = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
                temp_path = Path(stream.name)
                stream.write(checksum.digest())
                for array in arrays:
                    stream.write(array)
            os.replace(temp_path, path)
        except OSError as exc:
            logger.warning("could not write benchmark index cache %s: %s", path, exc)
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logger.warning(
                        "could not remove temporary benchmark index %s: %s",
                        temp_path,
                        cleanup_error,
                    )

    def _index_texts(self, source, suffix, benchmark_path):
        texts = self._iter_benchmark_texts(source, suffix)
        if self.deduplicate_reference_texts:
            hashes = [self._ngram_hashes(text) for text in self._distinct_normalized_texts(texts)]
        else:
            hashes = [self._ngram_hashes(self._normalize(text)) for text in texts]

        if not hashes:
            logger.warning(
                "benchmark file %r contains no usable text, %s " "will keep every sample.",
                benchmark_path,
                OP_NAME,
            )
            return np.empty(0, dtype=np.uint64)

        merged = np.concatenate(hashes)
        del hashes
        if merged.size == 0:
            # every benchmark document is shorter than ngram_size
            logger.warning(
                "no %d-gram could be built from the benchmark file %r, "
                "consider lowering ngram_size; %s will keep every sample.",
                self.ngram_size,
                benchmark_path,
                OP_NAME,
            )
            return np.empty(0, dtype=np.uint64)

        # The concatenation owns its buffer, so it can be sorted in place.
        merged.sort()
        keep = np.empty(merged.size, dtype=np.bool_)
        keep[0] = True
        np.not_equal(merged[1:], merged[:-1], out=keep[1:])
        index = merged[keep]
        logger.info(
            "%s indexed %d distinct %d-grams from %r",
            OP_NAME,
            index.size,
            self.ngram_size,
            benchmark_path,
        )
        return index

    def _distinct_normalized_texts(self, texts):
        seen_texts = set()
        remaining_text_bytes = INDEX_SEEN_TEXT_BYTES
        for text in texts:
            normalized = self._normalize(text)
            if normalized in seen_texts:
                continue
            if len(seen_texts) < INDEX_SEEN_TEXTS:
                text_bytes = sys.getsizeof(normalized)
                if text_bytes <= remaining_text_bytes:
                    seen_texts.add(normalized)
                    remaining_text_bytes -= text_bytes
            yield normalized

    def _iter_benchmark_texts(self, source, suffix):
        """Yield the raw text of every benchmark record."""
        if suffix == ".txt":
            for line in source:
                line = line.strip()
                if line:
                    yield line
            return

        if suffix == ".jsonl":
            for line in source:
                if not line.strip():
                    continue
                text = self._pick_text(json.loads(line))
                if text:
                    yield text
            return

        payload = json.load(source)
        if isinstance(payload, dict):
            if self.benchmark_text_key in payload:
                # A single record, e.g. {"text": "..."}.
                payload = [payload]
            else:
                # A wrapper object, e.g. {"data": [{...}, {...}]}.
                records = []
                for value in payload.values():
                    if isinstance(value, list):
                        records.extend(value)
                    else:
                        records.append(value)
                payload = records
        for record in payload:
            text = self._pick_text(record)
            if text:
                yield text

    def _pick_text(self, record):
        """Extract the text to match from one benchmark record."""
        if isinstance(record, str):
            return record
        if isinstance(record, dict):
            value = record.get(self.benchmark_text_key)
            if value is None:
                raise ValueError(
                    f"field {self.benchmark_text_key!r} not found in a "
                    f"benchmark record with keys {sorted(record)[:10]}; "
                    "set benchmark_text_key accordingly"
                )
            if isinstance(value, (list, tuple)):
                return "\n".join(str(item) for item in value)
            return str(value)
        return str(record)

    # ---------------------------------------------------------------- #
    # text processing
    # ---------------------------------------------------------------- #
    def _normalize(self, text):
        """Normalize a text so that the index and the samples match."""
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        text = unicodedata.normalize("NFKC", text)
        if self.lowercase:
            text = text.lower()
        if self.normalize_whitespace:
            text = re.sub(r"\s+", " ", text).strip()
        return text

    def _ngram_hashes(self, text):
        """Return the hashes of all n-grams of a normalized text."""
        size = self.ngram_size
        blake2b = hashlib.blake2b
        if self.tokenization == "char":
            count = max(0, len(text) - size + 1)
            digests = (blake2b(text[i : i + size].encode("utf-8"), digest_size=8).digest() for i in range(count))
        else:
            tokens = text.split()
            count = max(0, len(tokens) - size + 1)
            # Keep word boundaries in the hash input.
            digests = (
                blake2b(" ".join(tokens[i : i + size]).encode("utf-8"), digest_size=8).digest() for i in range(count)
            )
        if not count:
            return np.empty(0, dtype=np.uint64)

        # Existing indexes interpret BLAKE2b digests as big-endian integers.
        # Decode in blocks to bound the temporary byte strings for long texts.
        if count <= NGRAM_HASH_BLOCK_SIZE:
            return np.frombuffer(b"".join(digests), dtype=">u8").astype(np.uint64)
        hashes = np.empty(count, dtype=np.uint64)
        for start in range(0, count, NGRAM_HASH_BLOCK_SIZE):
            chunk = b"".join(islice(digests, NGRAM_HASH_BLOCK_SIZE))
            hashes[start : start + NGRAM_HASH_BLOCK_SIZE] = np.frombuffer(chunk, dtype=">u8")
        return hashes

    @staticmethod
    def _lookup_hashes(index, hashes, *, sorted_hashes=False):
        if sorted_hashes and index.size >= MIN_PARTITIONED_INDEX_HASHES and hashes.size >= MIN_PARTITIONED_QUERY_HASHES:
            # Search each sorted query slice within its matching 6-bit prefix.
            # The smaller reference ranges improve locality during lookup.
            index_cuts = np.concatenate(([0], index.searchsorted(HASH_LOOKUP_PREFIX_EDGES), [index.size]))
            query_cuts = np.concatenate(([0], hashes.searchsorted(HASH_LOOKUP_PREFIX_EDGES), [hashes.size]))
            positions = np.empty(hashes.size, dtype=np.intp)
            for left, right, start, end in zip(index_cuts[:-1], index_cuts[1:], query_cuts[:-1], query_cuts[1:]):
                if start != end:
                    positions[start:end] = left + index[left:right].searchsorted(hashes[start:end])
        else:
            positions = np.searchsorted(index, hashes)
        positions = np.clip(positions, 0, index.size - 1)
        return positions, index[positions] == hashes

    def _matched_positions(self, index, hashes):
        if index.size == 0 or hashes.size == 0:
            return np.empty(0, dtype=np.intp)
        positions, found = self._lookup_hashes(index, hashes)
        return positions[found]

    def _count_hits(self, hashes):
        return self._matched_positions(self._index, hashes).size

    def _set_single_stats(self, stats, size, hits):
        if self._score_provenance is not None:
            stats[self._provenance_key] = self._score_provenance
        else:
            stats.pop(self._provenance_key, None)
        if self._reference_provenance is not None:
            stats[self._reference_key] = self._reference_provenance
        elif self._reference_key != self.contamination_ngram_count_key:
            stats.pop(self._reference_key, None)
        hits = int(hits)
        stats[self.contamination_ngram_count_key] = hits
        stats[self.contamination_ratio_key] = hits / size if size else 0.0

    def _count_suite_hits(self, hashes):
        for names, index, membership in self._suite_blocks:
            matched = self._matched_positions(index, hashes)
            if membership is None:
                yield names[0], matched.size
                continue
            masks = membership[matched]
            for bit, name in enumerate(names):
                yield name, np.count_nonzero(masks & membership.dtype.type(1 << bit))

    def _suite_stats_current(self, stats, text_signature):
        breakdown = stats.get(self.contamination_breakdown_key)
        return (
            self._score_provenance is None
            and (
                self._reference_key not in stats
                or self._reference_key in (self.contamination_ngram_count_key, self.contamination_breakdown_key)
            )
            and isinstance(breakdown, dict)
            and breakdown.get("signature") == self._suite_signature
            and breakdown.get("text_signature") == text_signature
            and self.contamination_ratio_key in stats
            and self.contamination_ngram_count_key in stats
        )

    def _set_suite_stats(self, stats, text_signature, size, counts):
        suite_scores = {}
        max_hits = 0
        for name, hits in counts:
            hits = int(hits)
            suite_scores[name] = {"ngram_count": hits, "ratio": hits / size if size else 0.0}
            max_hits = max(max_hits, hits)
        stats[self.contamination_ratio_key] = max_hits / size if size else 0.0
        stats[self.contamination_ngram_count_key] = max_hits
        if self._score_provenance is not None:
            stats[self._provenance_key] = self._score_provenance
        else:
            stats.pop(self._provenance_key, None)
        if self._reference_key not in (self.contamination_ngram_count_key, self.contamination_breakdown_key):
            stats.pop(self._reference_key, None)
        stats[self.contamination_breakdown_key] = {
            "signature": self._suite_signature,
            "text_signature": text_signature,
            "suites": suite_scores,
        }

    def _compute_suite_stats(self, sample):
        stats = sample[Fields.stats]
        text = self._normalize(sample.get(self.text_key))
        signature = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not self._suite_stats_current(stats, signature):
            hashes = np.unique(self._ngram_hashes(text))
            self._set_suite_stats(stats, signature, hashes.size, self._count_suite_hits(hashes))
        return sample

    def _score_hash_batch(self, rows):
        # Each row has its own distinct hashes. A hash shared across rows needs
        # just one search per index block, then contributes to each original row.
        lengths = [hashes.size for _, _, hashes in rows]
        starts = np.cumsum([0, *lengths[:-1]], dtype=np.intp)
        unique, inverse = np.unique(np.concatenate([row[2] for row in rows]), return_inverse=True)
        if self._suite_blocks is None:
            if self._index.size:
                _, found = self._lookup_hashes(self._index, unique, sorted_hashes=True)
                hits = np.add.reduceat(found[inverse], starts, dtype=np.intp)
            else:
                hits = np.zeros(len(rows), dtype=np.intp)
            for (stats, _, hashes), count in zip(rows, hits, strict=True):
                self._set_single_stats(stats, hashes.size, count)
            return

        suite_counts = {}
        for names, index, membership in self._suite_blocks:
            if not index.size:
                suite_counts.update({name: np.zeros(len(rows), dtype=np.intp) for name in names})
                continue
            positions, found = self._lookup_hashes(index, unique, sorted_hashes=True)
            if membership is None:
                suite_counts[names[0]] = np.add.reduceat(found[inverse], starts, dtype=np.intp)
                continue
            masks = np.zeros(unique.size, dtype=membership.dtype)
            masks[found] = membership[positions[found]]
            row_masks = masks[inverse]
            for bit, name in enumerate(names):
                hits = (row_masks & membership.dtype.type(1 << bit)) != 0
                suite_counts[name] = np.add.reduceat(hits, starts, dtype=np.intp)

        for position, (stats, signature, hashes) in enumerate(rows):
            counts = ((name, hits[position]) for name, hits in suite_counts.items())
            self._set_suite_stats(stats, signature, hashes.size, counts)

    # ---------------------------------------------------------------- #
    # operator interface
    # ---------------------------------------------------------------- #
    def _add_stats_column(self, dataset):
        fields = [
            pa.field(self.contamination_ngram_count_key, pa.int64()),
            pa.field(self.contamination_ratio_key, pa.float64()),
        ]
        if self._score_provenance is not None:
            fields.insert(0, pa.field(self._provenance_key, pa.string()))
        if self._reference_provenance is not None:
            fields.insert(0, pa.field(self._reference_key, pa.string()))
        if self._suite_blocks is not None:
            score = pa.struct([pa.field("ngram_count", pa.int64()), pa.field("ratio", pa.float64())])
            suites = pa.struct([pa.field(name, score) for names, _, _ in self._suite_blocks for name in names])
            breakdown = pa.struct(
                [
                    pa.field("signature", pa.string()),
                    pa.field("text_signature", pa.string()),
                    pa.field("suites", suites),
                ]
            )
            fields.append(pa.field(self.contamination_breakdown_key, breakdown))
        # An empty Python dict can be inferred as JSON by Datasets.
        column = pa.StructArray.from_arrays(
            [pa.nulls(len(dataset), type=field.type) for field in fields], fields=fields
        )
        return dataset.add_column(Fields.stats, column)

    def _creates_stats_column(self):
        return self._suite_blocks is not None and self._score_provenance is None and self.is_batched_op()

    @contextmanager
    def _suite_worker(self, scorer, workers):
        if self._suite_blocks is None:
            yield partial(scorer)
            return
        size = sum(hashes.nbytes + (0 if masks is None else masks.nbytes) for _, hashes, masks in self._suite_blocks)
        if workers < MIN_SHARED_INDEX_WORKERS or size < MIN_SHARED_INDEX_BYTES:
            yield partial(scorer)
            return

        with ExitStack() as stack:
            try:
                directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="dj-suite-index-")))
                path = directory / "blocks.bin"
                blocks = []
                with path.open("wb") as stream:
                    for names, index, membership in self._suite_blocks:
                        mask_dtype = None if membership is None else membership.dtype
                        blocks.append((names, index.size, index.dtype, mask_dtype, stream.tell()))
                        stream.write(index)
                        if membership is not None:
                            stream.write(membership)
            except OSError as exc:
                logger.warning("could not share suite indexes with scoring workers: %s", exc)
                yield partial(scorer)
                return
            state = {
                key: value
                for key, value in self.__dict__.items()
                if key not in self._NON_FINGERPRINT_ATTRS and not callable(value)
            }
            callback = _MappedSuiteScorer(state, path, blocks, scorer.__name__)
            try:
                yield callback
            finally:
                callback.close()

    def _map_stats(self, dataset):
        if (
            self.batch_mode is not None
            or not self.skip_op_error
            or self.turbo
            or self.text_key == Fields.stats
            or self.text_key not in dataset.column_names
            or is_ray_mode()
            or type(self) is not BenchmarkContaminationFilter
            or getattr(self.compute_stats, "__wrapped__", None) != self.compute_stats_single
        ):
            return super()._map_stats(dataset)

        scorer = self._score_suite_batch_with_row_fallback
        options = {
            "num_proc": self.runtime_np(),
            "with_rank": self.use_cuda(),
            "batched": True,
            "batch_size": self.batch_size,
            "desc": self._name + "_compute_stats",
        }
        original_format = dataset.format
        columns = [name for name in dataset.column_names if name in (self.text_key, Fields.stats)]
        project = (
            dataset._indices is None
            and not options["with_rank"]
            and original_format["type"] is None
            and set(original_format["columns"]) == set(dataset.column_names)
            and len(dataset) > 0
            and len(columns) < len(dataset.column_names)
            and SCORE_ROW_POSITION not in columns
            # Known malformed stats already use the row-local fallback. Avoid
            # projecting a batch that is expected to lose rows.
            and not dataset.data.column(Fields.stats).null_count
        )
        source = dataset
        if project:
            # Avoid rewriting payload columns in every scoring worker's Arrow cache.
            source = dataset.select_columns(columns)
            # The result will still reference the original Arrow buffers.
            source.need_to_cleanup_caches = False
            options.update(with_indices=True, remove_columns=columns)
            scorer = self._score_suite_batch_with_positions
        fingerprint = generate_fingerprint(dataset, scorer, **options)
        with self._suite_worker(scorer, min(len(source), options["num_proc"] or 1)) as worker:
            scores = source.map(worker, new_fingerprint=fingerprint, **options)
        if not project:
            return scores
        if not len(scores):
            return dataset.select([])

        stats = scores.data.column(Fields.stats)
        payload = dataset.remove_columns(Fields.stats)
        if len(scores) != len(dataset):
            # Unexpected scoring failures can drop rows even for valid input
            # stats. Compact the selected payload in Arrow before attaching
            # scores so the reducer sees the same physical and logical rows.
            positions = scores.data.column(SCORE_ROW_POSITION).to_numpy()
            payload = payload.select(positions, keep_in_memory=True)
            if payload._indices is not None:
                payload = payload.with_format("arrow")
                payload.need_to_cleanup_caches = False
                payload = payload.flatten_indices()
                payload.reset_format()
        with_stats = payload.add_column(
            Fields.stats,
            stats,
            feature=scores.features[Fields.stats],
            new_fingerprint=generate_fingerprint(dataset, "attach_contamination_suite_stats", scores._fingerprint),
        )
        return with_stats.select_columns(dataset.column_names)

    def _score_suite_batch_with_positions(self, samples, indices):
        return self._score_suite_batch_with_row_fallback(samples, indices=indices)

    @convert_arrow_to_python
    def _score_suite_batch_with_row_fallback(self, samples, context=False, *, indices=None):
        input_keys = tuple(samples)
        failed_rows = set()
        try:
            # Scoring changes top-level stats fields. Copy them so a failed
            # batch can be retried against the original per-row stats.
            columns = {Fields.stats: [copy(stats) for stats in samples[Fields.stats]]}
            if self.text_key in input_keys:
                columns[self.text_key] = samples[self.text_key]
            scored = self.compute_stats_batched(columns, context=context, failed_rows=failed_rows)
            batch_stats = scored[Fields.stats]
        except Exception:
            # A batch-level error cannot be attributed to an individual row.
            batch_stats = None
        if batch_stats is not None and not failed_rows:
            result = {Fields.stats: batch_stats}
            if indices is not None:
                result[SCORE_ROW_POSITION] = indices
            return result

        columns = {key: samples[key] for key in input_keys}
        output_keys = input_keys if indices is None else (Fields.stats,)
        kept = {key: [] for key in output_keys}
        if indices is not None:
            kept[SCORE_ROW_POSITION] = []
        for offset in range(len(columns[Fields.stats])):
            if batch_stats is None or offset in failed_rows:
                row = {key: [values[offset]] for key, values in columns.items()}
                scored = self.compute_stats(row, context=context)
                if not scored[Fields.stats]:
                    continue
                for key in output_keys:
                    kept[key].append(scored[key][0])
            else:
                for key in output_keys:
                    kept[key].append(batch_stats[offset] if key == Fields.stats else columns[key][offset])
            if indices is not None:
                kept[SCORE_ROW_POSITION].append(indices[offset])
        return kept

    def compute_stats_batched(self, samples, context=False, *, failed_rows=None):
        single = self._suite_blocks is None
        if single and context:
            return super().compute_stats_batched(samples, context=context)
        if Fields.stats not in samples:
            # Create empty stats in this batch. A separate map starts another
            # process pool for the local multi-worker executor.
            samples[Fields.stats] = [{} for _ in range(len(next(iter(samples.values()))))]
        stats_column = samples[Fields.stats]
        texts = samples.get(self.text_key)
        if texts is None:
            texts = [None] * len(stats_column)
        pending = []
        size = 0
        for offset, (text, stats) in enumerate(zip(texts, stats_column, strict=True)):
            try:
                if single and stats.get(self.contamination_ratio_key) is not None and self._score_provenance is None:
                    continue
                text = self._normalize(text)
                signature = None
                if not single:
                    signature = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if self._suite_stats_current(stats, signature):
                        continue
                hashes = np.unique(self._ngram_hashes(text))
                if not hashes.size or hashes.size > MAX_BATCH_HASHES:
                    if single:
                        self._set_single_stats(stats, hashes.size, self._count_hits(hashes))
                    else:
                        self._set_suite_stats(stats, signature, hashes.size, self._count_suite_hits(hashes))
                    continue
            except Exception:
                if failed_rows is None:
                    raise
                failed_rows.add(offset)
                continue
            if size + hashes.size > MAX_BATCH_HASHES:
                self._score_hash_batch(pending)
                pending = []
                size = 0
            pending.append((stats, signature, hashes))
            size += hashes.size
        if pending:
            self._score_hash_batch(pending)
        return samples

    def compute_stats_single(self, sample, context=False):
        if self._suite_blocks is not None:
            return self._compute_suite_stats(sample)
        stats = sample[Fields.stats]
        if self._score_provenance is None and stats.get(self.contamination_ratio_key) is not None:
            return sample

        text = self._normalize(sample.get(self.text_key))
        hashes = np.unique(self._ngram_hashes(text))
        self._set_single_stats(stats, hashes.size, self._count_hits(hashes))
        return sample

    def process_single(self, sample):
        return sample[Fields.stats][self.contamination_ratio_key] <= self.threshold

    @staticmethod
    def _ratio_mask(stats, ratio_key, threshold):
        return pc.less_equal(pc.struct_field(stats, [ratio_key]), threshold)

    def _rejected_batches(self, dataset, ratio_key, threshold):
        """Yield the score batches and positions of rejected logical rows."""
        projected = dataset.with_format("arrow", columns=[Fields.stats])
        offset = 0
        batch_size = self.batch_size if self.batch_size and self.batch_size > 0 else DEFAULT_BATCH_SIZE
        for batch in projected.iter(batch_size=batch_size):
            stats = batch[Fields.stats]
            rejected = pc.indices_nonzero(pc.invert(self._ratio_mask(stats, ratio_key, threshold)))
            if len(rejected):
                yield offset, stats, rejected
            offset += batch.num_rows

    def _rejection_ranks(self, batches, ratio_key):
        count_key = self.contamination_ngram_count_key
        for offset, stats, rejected in batches:
            ratios = pc.take(pc.struct_field(stats, [ratio_key]), rejected).to_pylist()
            count_field = stats.type.get_field_index(count_key)
            if count_field >= 0 and pa.types.is_integer(stats.type[count_field].type):
                counts = pc.take(pc.struct_field(stats, [count_key]), rejected).to_pylist()
            else:
                counts = [0] * len(rejected)
            for index, ratio, count in zip(rejected.to_pylist(), ratios, counts):
                # Earlier logical rows win ties, regardless of physical shards.
                yield (
                    -math.inf if math.isnan(ratio) else ratio,
                    count or 0,
                    -(offset + index),
                )

    def _trace_rejections(self, tracer, dataset, ratio_key, threshold):
        if tracer.is_collection_complete(self._name):
            return
        batches = self._rejected_batches(dataset, ratio_key, threshold)
        if self.trace_order == "highest_overlap":
            ranks = heapq.nlargest(tracer.show_num, self._rejection_ranks(batches, ratio_key))
            positions = (-index for _, _, index in ranks)
        else:
            positions = (offset + index for offset, _, rejected in batches for index in rejected.to_pylist())

        # Decode complete records only for trace entries.
        for index in islice(positions, tracer.show_num):
            if not tracer.collect_filter_sample(self._name, dataset[index], False):
                break

    def _can_reduce_columnar(self, dataset, original_format, ratio_key):
        if (
            getattr(self.process, "__wrapped__", None) != self.process_single
            or type(self).process_single is not BenchmarkContaminationFilter.process_single
            or original_format["type"] is not None
            or set(original_format["columns"]) != set(dataset.column_names)
            or Fields.stats not in dataset.column_names
            or type(self.threshold) not in (float, int)
            or (isinstance(self.threshold, int) and self.threshold > 2**53)
        ):
            return False

        # The scorer writes a non-null double. Fall back for user-supplied stats
        # with another type or missing values, so the usual predicate handles errors.
        stats_type = dataset.data.schema.field(Fields.stats).type
        if not pa.types.is_struct(stats_type) or stats_type.get_field_index(ratio_key) < 0:
            return False
        ratios = pc.struct_field(dataset.data.column(Fields.stats), [ratio_key])
        return ratios.type == pa.float64() and not ratios.null_count

    def _filter_dataset(self, dataset, *, tracer=None):
        ratio_key = self.contamination_ratio_key
        original_format = dataset.format
        if not self._can_reduce_columnar(dataset, original_format, ratio_key):
            if tracer is not None and len(dataset) and self.trace_order == "highest_overlap":
                raise ValueError("trace_order='highest_overlap' requires columnar contamination scores")
            return super()._filter_dataset(dataset, tracer=tracer)

        # Only the score column is needed here. Keep this scan inline and avoid
        # serializing the bound predicate (which would carry the whole index).
        threshold = float(self.threshold)
        filtered = dataset.with_format("arrow").filter(
            self._ratio_mask,
            input_columns=[Fields.stats],
            fn_kwargs={"ratio_key": ratio_key, "threshold": threshold},
            batched=True,
            batch_size=self.batch_size,
            desc=self._name + "_process",
        )
        filtered.set_format(
            columns=original_format["columns"],
            output_all_columns=original_format["output_all_columns"],
            **original_format["format_kwargs"],
        )
        if tracer is not None and len(filtered) < len(dataset):
            self._trace_rejections(tracer, dataset, ratio_key, threshold)
        return filtered
