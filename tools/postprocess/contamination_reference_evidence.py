"""Verify pooled contamination scores and identify the best matching reference line."""

import argparse
import hashlib
import heapq
import json
import math
import re
import sqlite3
import struct
import tempfile
import unicodedata
from collections import Counter
from contextlib import closing
from itertools import groupby, islice, pairwise
from operator import itemgetter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.contamination_provenance import (
    contamination_reference_provenance,
)
from tools.postprocess.contamination_review import (
    _atomic_output,
    _file_version,
    _read_shard_manifest,
    _stage_shared_payloads,
    _verify_shard_receipts,
    build_review_queue,
)

EVIDENCE_COLUMN = "reference_evidence"
EVIDENCE_TYPE = pa.struct(
    [
        pa.field("reference_line", pa.int64()),
        pa.field("matching_ngram_count", pa.int64()),
        pa.field("overlap_ratio", pa.float64()),
    ]
)


def _normalize_text(text, lowercase, normalize_whitespace):
    if not isinstance(text, str):
        raise ValueError("expected string text in candidates and references")
    text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if normalize_whitespace:
        text = " ".join(text.split())
    return text


def _grams(text, size):
    return {text[i : i + size] for i in range(len(text) - size + 1)}


_REFERENCE_BATCH_CHARS = 128 * 1024
_NGRAM_BITMAP_SIZE = 1 << 22


def _codepoints(text):
    return np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")


def _ngram_bucket_ids(columns, length):
    hashes = np.zeros(length, dtype=np.uint32)
    for column in columns:
        np.multiply(hashes, 16777619, out=hashes)
        np.bitwise_xor(hashes, column, out=hashes)
    return hashes & (_NGRAM_BITMAP_SIZE - 1)


def _ngram_bitmap(grams, size):
    bitmap = np.zeros(_NGRAM_BITMAP_SIZE, dtype=np.bool_)
    iterator = iter(grams)
    while chunk := list(islice(iterator, 8192)):
        columns = _codepoints("".join(chunk)).reshape(-1, size).T
        bitmap[_ngram_bucket_ids(columns, len(chunk))] = True
    return bitmap


def _screen_reference_batch(batch, size, bitmap):
    lines, texts = zip(*batch, strict=True)
    ends = np.cumsum([len(text) for text in texts])
    starts = np.r_[0, ends[:-1]]
    chars = _codepoints("".join(texts))
    windows = len(chars) - size + 1
    columns = (chars[offset : offset + windows] for offset in range(size))
    positions = np.flatnonzero(bitmap[_ngram_bucket_ids(columns, windows)])
    rows = np.searchsorted(ends, positions, side="right")
    valid = positions + size <= ends[rows]
    rows, positions = rows[valid], positions[valid]
    offsets = (positions - starts[rows]).tolist()
    for row, hits in groupby(zip(rows.tolist(), offsets, strict=True), key=itemgetter(0)):
        text = texts[row]
        yield lines[row], {text[offset : offset + size] for _, offset in hits}


def _reference_grams(reference, digest, size, field, postings, lowercase, normalize_whitespace):
    # Fingerprints screen only negatives. Every surviving window still uses
    # the exact character string when it is looked up in the postings.
    bitmap = None
    if 6 <= size <= 32 and 0 < len(postings) <= _NGRAM_BITMAP_SIZE // 4:
        if reference.stat().st_size >= _REFERENCE_BATCH_CHARS:
            bitmap = _ngram_bitmap(postings, size)
    batch = []
    chars = 0
    with reference.open("rb") as stream:
        for line, raw in enumerate(stream, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            record = json.loads(raw)
            if not isinstance(record, dict) or field not in record:
                raise ValueError(f"missing reference field {field!r} at line {line}")
            text = _normalize_text(record[field], lowercase, normalize_whitespace)
            if not postings or len(text) < size:
                continue
            if batch and chars + len(text) > _REFERENCE_BATCH_CHARS:
                yield from _screen_reference_batch(batch, size, bitmap)
                batch.clear()
                chars = 0
            if bitmap is None or len(text) > _REFERENCE_BATCH_CHARS:
                yield line, _grams(text, size)
            else:
                batch.append((line, text))
                chars += len(text)
    if batch:
        yield from _screen_reference_batch(batch, size, bitmap)


def _scan_reference_evidence(texts, reference, size, reference_text_key, *, lowercase, normalize_whitespace):
    """Find exact per-reference matches with memory bounded by the candidate n-grams."""
    postings = {}
    sizes = []
    for index, text in enumerate(texts):
        query = _grams(_normalize_text(text, lowercase, normalize_whitespace), size)
        sizes.append(len(query))
        for gram in query:
            posting = postings.get(gram)
            if posting is None:
                postings[gram] = index
            elif isinstance(posting, int):
                postings[gram] = [posting, index]
            else:
                posting.append(index)

    matches = [0] * len(sizes)
    lines = [None] * len(sizes)
    seen = set()
    digest = hashlib.sha256()
    for line_number, grams in _reference_grams(
        reference, digest, size, reference_text_key, postings, lowercase, normalize_whitespace
    ):
        counts = Counter()
        for gram in grams:
            posting = postings.get(gram)
            if posting is None:
                continue
            seen.add(gram)
            if isinstance(posting, int):
                counts[posting] += 1
            else:
                counts.update(posting)
        for index, overlap in counts.items():
            if overlap > matches[index]:
                matches[index] = overlap
                lines[index] = line_number

    pooled = Counter()
    for gram in seen:
        posting = postings[gram]
        if isinstance(posting, int):
            pooled[posting] += 1
        else:
            pooled.update(posting)
    evidence = [
        {"reference_line": line, "matching_ngram_count": hit, "overlap_ratio": hit / size if size else 0.0}
        for line, hit, size in zip(lines, matches, sizes, strict=True)
    ]
    return evidence, [pooled[index] for index in range(len(sizes))], sizes, digest.hexdigest()


_EVIDENCE_RECORD = struct.Struct("<qqqq")


def _cached_reference_evidence(
    texts, reference, size, reference_text_key, cache_path, *, lowercase, normalize_whitespace
):
    settings = {"lowercase": lowercase, "normalize_whitespace": normalize_whitespace}
    digester = hashlib.sha256()
    with reference.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digester.update(block)
    digest = digester.hexdigest()
    scope = hashlib.sha256(
        json.dumps(
            [
                "char-evidence-v1",
                digest,
                size,
                reference_text_key,
                lowercase,
                normalize_whitespace,
                unicodedata.unidata_version,
            ],
            ensure_ascii=True,
        ).encode("ascii")
    ).digest()
    keys = []
    distinct = {}
    for text in texts:
        if not isinstance(text, str):
            raise ValueError("expected string text in candidates and references")
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
        keys.append(key)
        distinct.setdefault(key, text)
    if not keys:
        return _scan_reference_evidence((), reference, size, reference_text_key, **settings)

    cache_path = Path(cache_path).resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    missing = {}
    try:
        with closing(sqlite3.connect(cache_path)) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS evidence_cache_v1 (scope BLOB NOT NULL, candidate BLOB NOT NULL, "
                "record BLOB NOT NULL, checksum BLOB NOT NULL, PRIMARY KEY (scope, candidate)) WITHOUT ROWID"
            )
            for key, text in distinct.items():
                row = database.execute(
                    "SELECT record, checksum FROM evidence_cache_v1 WHERE scope = ? AND candidate = ?", (scope, key)
                ).fetchone()
                if row is not None:
                    record, checksum = row
                    if (
                        isinstance(record, bytes)
                        and len(record) == _EVIDENCE_RECORD.size
                        and hashlib.sha256(scope + key + record).digest() == checksum
                    ):
                        line, hit, pooled, count = _EVIDENCE_RECORD.unpack(record)
                        if line >= 0 and bool(line) == bool(hit) == bool(pooled) and 0 <= hit <= pooled <= count:
                            records[key] = (line, hit, pooled, count)
                            continue
                missing[key] = text

            if missing:
                evidence, pooled, sizes, scanned_digest = _scan_reference_evidence(
                    missing.values(), reference, size, reference_text_key, **settings
                )
                if scanned_digest != digest:
                    raise ValueError("reference file changed while computing cached evidence")
                additions = []
                for key, match, pooled_count, count in zip(missing, evidence, pooled, sizes, strict=True):
                    values = (match["reference_line"] or 0, match["matching_ngram_count"], pooled_count, count)
                    records[key] = values
                    record = _EVIDENCE_RECORD.pack(*values)
                    additions.append((scope, key, record, hashlib.sha256(scope + key + record).digest()))
                with database:
                    database.executemany("INSERT OR REPLACE INTO evidence_cache_v1 VALUES (?, ?, ?, ?)", additions)
    except sqlite3.Error as exc:
        raise ValueError(f"cannot use reference evidence cache {cache_path}: {exc}") from exc

    evidence, pooled, sizes = [], [], []
    for key in keys:
        line, hit, pooled_count, count = records[key]
        evidence.append(
            {
                "reference_line": line or None,
                "matching_ngram_count": hit,
                "overlap_ratio": hit / count if count else 0.0,
            }
        )
        pooled.append(pooled_count)
        sizes.append(count)
    return evidence, pooled, sizes, digest


def reference_evidence(
    texts,
    reference,
    size,
    reference_text_key,
    *,
    lowercase=True,
    normalize_whitespace=True,
    reference_evidence_cache=None,
):
    """Find exact reference evidence and optionally reuse results from a local cache."""
    settings = {"lowercase": lowercase, "normalize_whitespace": normalize_whitespace}
    if reference_evidence_cache is not None:
        return _cached_reference_evidence(
            texts, reference, size, reference_text_key, reference_evidence_cache, **settings
        )
    return _scan_reference_evidence(texts, reference, size, reference_text_key, **settings)


def _validate_evidence_cache_path(cache, output, *inputs):
    if cache is not None:
        path = Path(cache).resolve()
        if path.is_relative_to(output) or path in inputs:
            raise ValueError("reference evidence cache must be separate from evidence inputs and output")


def _first_certified_prefix(evidence, ratios, counts, budget):
    # Each next pooled score upper-bounds all later single-reference scores.
    top = []
    for index, (ratio, count) in enumerate(zip(ratios, counts, strict=True)):
        if len(top) == budget and top[0][:2] >= (ratio, count):
            return [-row for _, _, row in sorted(top, reverse=True)], index
        if index == len(evidence) - 1:
            break
        row = evidence[index]
        priority = (row["overlap_ratio"], row["matching_ngram_count"], -index)
        if len(top) < budget:
            heapq.heappush(top, priority)
        elif priority > top[0]:
            heapq.heapreplace(top, priority)
    raise ValueError("the pooled boundary can outrank the reranked queue; increase the shortlist")


def _annotate_table(
    table,
    reference,
    *,
    ngram_size=13,
    text_key="text",
    reference_text_key="text",
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    lowercase=True,
    normalize_whitespace=True,
    budget=None,
    certify_tail=False,
    reference_evidence_cache=None,
    _reference_result=None,
    _verified_reference_provenance=None,
):
    if ngram_size <= 0 or (budget is not None and budget <= 0):
        raise ValueError("n-gram size and optional budget must be positive")
    if EVIDENCE_COLUMN in table.column_names:
        raise ValueError(f"candidate file already has a {EVIDENCE_COLUMN!r} column")
    if text_key not in table.column_names or Fields.stats not in table.column_names:
        raise ValueError("expected candidate text and score columns")
    stats = table[Fields.stats]
    if not pa.types.is_struct(stats.type) or stats.type.get_field_index(ratio_key) < 0:
        raise ValueError(f"expected a {ratio_key!r} field in {Fields.stats!r}")
    if not pa.types.is_floating(stats.type.field(ratio_key).type):
        raise ValueError(f"expected floating-point pooled overlap field {ratio_key!r}")
    if certify_tail and (budget is None or len(table) <= budget):
        raise ValueError("tail certification requires a budget and an extra pooled-score boundary row")
    if certify_tail and not pa.types.is_float64(stats.type.field(ratio_key).type):
        raise ValueError("tail certification requires double-precision pooled overlap scores")
    ratios = stats.combine_chunks().field(ratio_key).to_pylist()
    counts = (
        stats.combine_chunks().field(count_key).to_pylist()
        if stats.type.get_field_index(count_key) >= 0
        else [None] * len(table)
    )
    if _reference_result is None:
        _reference_result = reference_evidence(
            table[text_key].to_pylist(),
            reference,
            ngram_size,
            reference_text_key,
            lowercase=lowercase,
            normalize_whitespace=normalize_whitespace,
            reference_evidence_cache=reference_evidence_cache,
        )
    evidence, pooled, sizes, digest = _reference_result
    for index, (ratio, count, pooled_count, size) in enumerate(zip(ratios, counts, pooled, sizes, strict=True)):
        expected = pooled_count / size if size else 0.0
        if ratio is None or not math.isclose(ratio, expected, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(
                f"pooled overlap differs at candidate row {index + 1}; verify the reference and score settings"
            )
        if count is not None and count != pooled_count:
            raise ValueError(f"pooled matching n-gram count differs at candidate row {index + 1}")
        if certify_tail and (ratio != expected or count != pooled_count):
            raise ValueError("tail certification requires exact pooled overlap scores and counts")

    if certify_tail and any(left < right for left, right in pairwise(zip(ratios, counts, strict=True))):
        raise ValueError("tail certification requires a shortlist in pooled score order")

    table = table.append_column(EVIDENCE_COLUMN, pa.array(evidence, type=EVIDENCE_TYPE))
    certified_window = None
    if certify_tail:
        ranked, certified_window = _first_certified_prefix(evidence, ratios, counts, budget)
        table = table.take(pa.array(ranked, type=pa.int64()))
    elif budget is not None:
        # Python's stable sort preserves the original shortlist order on ties.
        ranked = sorted(
            range(len(evidence)),
            key=lambda index: (evidence[index]["overlap_ratio"], evidence[index]["matching_ngram_count"]),
            reverse=True,
        )[:budget]
        table = table.take(pa.array(ranked, type=pa.int64()))
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"huggingface", None)
    metadata.pop(b"pandas", None)
    metadata[b"reference_evidence"] = json.dumps(
        {
            "sha256": digest,
            "char_ngram": ngram_size,
            "lowercase": lowercase,
            "normalize_whitespace": normalize_whitespace,
            "reference_text_key": reference_text_key,
            "certified_against_tail": certify_tail,
            "certified_candidate_window": certified_window,
            **(
                {"score_reference_provenance": _verified_reference_provenance}
                if _verified_reference_provenance is not None
                else {}
            ),
        },
        sort_keys=True,
    ).encode("utf-8")
    return table.replace_schema_metadata(metadata)


def enrich_reference_evidence(candidates, reference, output, **options):
    """Add evidence and optionally rerank the supplied shortlist by one-reference overlap."""
    candidates, reference, output = (Path(path).resolve() for path in (candidates, reference, output))
    _validate_evidence_cache_path(options.get("reference_evidence_cache"), output, candidates, reference)
    if output in (candidates, reference):
        raise ValueError("output must be distinct from the candidate and reference files")
    candidate_version, reference_version = _file_version(candidates), _file_version(reference)
    table = _annotate_table(pq.read_table(candidates), reference, **options)
    with _atomic_output(output) as temporary:
        pq.write_table(table, temporary)
        if _file_version(candidates) != candidate_version or _file_version(reference) != reference_version:
            raise ValueError("candidate or reference file changed during evidence generation")
    return table.num_rows


def enrich_reference_evidence_batch(
    candidates,
    reference,
    output,
    *,
    ngram_size=13,
    text_key="text",
    reference_text_key="text",
    lowercase=True,
    normalize_whitespace=True,
    certify_tail=False,
    reference_evidence_cache=None,
    _candidate_window=None,
    **options,
):
    """Share one reference scan while keeping each shortlist's independent order and budget."""
    reference, output = Path(reference).resolve(), Path(output).resolve()
    candidates = [Path(path).resolve() for path in candidates]
    _validate_evidence_cache_path(reference_evidence_cache, output, reference, *candidates)
    names = [path.name for path in candidates]
    if not names or len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("batch candidate filenames must be unique")
    if output.exists():
        raise FileExistsError(f"batch output directory already exists: {output}")
    if ngram_size <= 0:
        raise ValueError("n-gram size must be positive")
    versions = {path: _file_version(path) for path in [*candidates, reference]}
    text_ids = {}
    table_ids = []
    for path in candidates:
        ids = []
        text_column = pq.read_table(path, columns=[text_key])[text_key]
        for text in text_column.to_pylist():
            if not isinstance(text, str):
                raise ValueError("expected string text in candidates")
            ids.append(text_ids.setdefault(text, len(text_ids)))
        table_ids.append(ids)

    evidence, pooled, sizes, digest = reference_evidence(
        text_ids,
        reference,
        ngram_size,
        reference_text_key,
        lowercase=lowercase,
        normalize_whitespace=normalize_whitespace,
        reference_evidence_cache=reference_evidence_cache,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(prefix=".reference-review-", dir=output.parent) as temporary:
        staged = Path(temporary) / "queues"
        staged.mkdir()
        for path, indices in zip(candidates, table_ids, strict=True):
            result = _annotate_table(
                pq.read_table(path),
                reference,
                ngram_size=ngram_size,
                text_key=text_key,
                reference_text_key=reference_text_key,
                lowercase=lowercase,
                normalize_whitespace=normalize_whitespace,
                certify_tail=certify_tail if _candidate_window is None else len(indices) > _candidate_window,
                _reference_result=(
                    [evidence[i] for i in indices],
                    [pooled[i] for i in indices],
                    [sizes[i] for i in indices],
                    digest,
                ),
                **options,
            )
            pq.write_table(result, staged / path.name)
            count += result.num_rows
        if any(_file_version(path) != version for path, version in versions.items()):
            raise ValueError("candidate or reference file changed during batch evidence generation")
        if output.exists():
            raise FileExistsError(f"batch output directory already exists: {output}")
        staged.rename(output)
    return count


def _validate_manifest_review(budget, candidate_window, threshold):
    if budget is None or budget <= 0 or candidate_window is None or candidate_window < budget or threshold is None:
        raise ValueError(
            "manifest reranking requires a threshold and a candidate window at least as large as the budget"
        )


def _expected_reference_provenance(reference, options):
    return contamination_reference_provenance(
        reference,
        text_key=options.get("text_key", "text"),
        reference_text_key=options.get("reference_text_key", "text"),
        ngram_size=options.get("ngram_size", 13),
        lowercase=options.get("lowercase", True),
        normalize_whitespace=options.get("normalize_whitespace", True),
    )


def rerank_cohort_manifests(
    cohorts,
    reference,
    output,
    *,
    budget,
    candidate_window,
    threshold,
    unique_id_key=None,
    payload_columns=None,
    union_payload_columns=False,
    require_score_provenance=False,
    require_reference_provenance=False,
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    **options,
):
    """Verify independent score cohorts and publish all evidence queues together."""
    _validate_manifest_review(budget, candidate_window, threshold)
    reference, output = (Path(path).resolve() for path in (reference, output))
    _validate_evidence_cache_path(options.get("reference_evidence_cache"), output, reference)
    if output.exists():
        raise FileExistsError(f"batch output directory already exists: {output}")
    cohorts = [[Path(path).resolve() for path in manifests] for manifests in cohorts]
    if not cohorts or not all(cohorts):
        raise ValueError("provide at least one scored manifest for each review cohort")

    versions = {reference: _file_version(reference)}
    verified = {}
    manifest_shards = {}
    provenance = _expected_reference_provenance(reference, options) if require_reference_provenance else None
    for manifest in dict.fromkeys(path for manifests in cohorts for path in manifests):
        versions[manifest] = _file_version(manifest)
        shards, receipts = _read_shard_manifest(manifest)
        manifest_shards[manifest] = shards
        for shard in shards:
            if shard not in versions:
                versions[shard] = _file_version(shard)
        _verify_shard_receipts(shards, receipts, versions, verified)
    cohort_shards = [{shard for manifest in cohort for shard in manifest_shards[manifest]} for cohort in cohorts]
    uses = Counter(shard for shards in cohort_shards for shard in shards)
    shared_shortlists = dict.fromkeys(shard for shard, count in uses.items() if count > 1)
    shared_shards = set(shared_shortlists)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cohort-review-", dir=output.parent) as temporary:
        root = Path(temporary)
        candidates = []
        plans = []
        for number, manifests in enumerate(cohorts, 1):
            shortlist = root / f"cohort-{number:03d}.parquet"
            plan = build_review_queue(
                None,
                shortlist,
                budget=candidate_window + 1,
                threshold=threshold,
                ratio_key=ratio_key,
                count_key=count_key,
                unique_id_key=unique_id_key,
                payload_columns=payload_columns,
                union_payload_columns=union_payload_columns,
                require_score_provenance=require_score_provenance or require_reference_provenance,
                shard_manifest=manifests,
                _expected_reference_provenance=provenance,
                _verified_shard_receipts=verified,
                _shared_shortlists=shared_shortlists,
                _plan_payload=bool(shared_shards),
            )
            candidates.append(shortlist)
            if shared_shards:
                plans.append(plan)
            for shard in cohort_shards[number - 1]:
                uses[shard] -= 1
                if uses[shard] == 0:
                    shared_shortlists.pop(shard, None)
        if plans:
            payloads = _stage_shared_payloads(plans, shared_shards, root / "payloads")
            for plan, shortlist in zip(plans, candidates, strict=True):
                pq.write_table(plan.load(payloads), shortlist)
            plans.clear()
            payloads.clear()
        staged = root / "queues"
        count = enrich_reference_evidence_batch(
            candidates,
            reference,
            staged,
            budget=budget,
            ratio_key=ratio_key,
            count_key=count_key,
            _candidate_window=candidate_window,
            _verified_reference_provenance=provenance,
            **options,
        )
        if any(_file_version(path) != version for path, version in versions.items()):
            raise ValueError("scored shard, manifest or reference changed during cohort review")
        if output.exists():
            raise FileExistsError(f"batch output directory already exists: {output}")
        staged.rename(output)
    return count


def rerank_review_manifests(
    shard_manifest,
    reference,
    output,
    *,
    budget,
    candidate_window,
    threshold,
    unique_id_key=None,
    payload_columns=None,
    union_payload_columns=False,
    require_score_provenance=False,
    require_reference_provenance=False,
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    **options,
):
    """Build and rerank a single pooled shortlist, certifying before publishing."""
    reference, output = (Path(path).resolve() for path in (reference, output))
    _validate_evidence_cache_path(options.get("reference_evidence_cache"), output, reference)
    if reference == output:
        raise ValueError("output must be distinct from the reference file")
    _validate_manifest_review(budget, candidate_window, threshold)
    reference_version = _file_version(reference)
    provenance = _expected_reference_provenance(reference, options) if require_reference_provenance else None

    def annotate(table):
        result = _annotate_table(
            table,
            reference,
            budget=budget,
            ratio_key=ratio_key,
            count_key=count_key,
            certify_tail=len(table) > candidate_window,
            _verified_reference_provenance=provenance,
            **options,
        )
        if _file_version(reference) != reference_version:
            raise ValueError("reference file changed during evidence generation")
        return result

    return build_review_queue(
        None,
        output,
        budget=candidate_window + 1,
        threshold=threshold,
        ratio_key=ratio_key,
        count_key=count_key,
        unique_id_key=unique_id_key,
        payload_columns=payload_columns,
        union_payload_columns=union_payload_columns,
        require_score_provenance=require_score_provenance or require_reference_provenance,
        shard_manifest=shard_manifest,
        _transform_queue=annotate,
        _expected_reference_provenance=provenance,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--candidates", type=Path)
    inputs.add_argument("--batch-candidates", nargs="+", type=Path, help="Shortlists sharing one reference scan")
    inputs.add_argument("--shard-manifest", nargs="+", type=Path, help="Ordered score manifests for a certified review")
    inputs.add_argument(
        "--cohort-manifests",
        action="append",
        nargs="+",
        type=Path,
        metavar="MANIFEST",
        help="Score manifests for one cohort. Repeat for separate review queues and one reference scan.",
    )
    for name in ("reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--ngram-size", default=13, type=int)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--reference-text-key", default="text")
    parser.add_argument(
        "--reference-evidence-cache", type=Path, help="Reuse exact reference results in a local SQLite file"
    )
    parser.add_argument("--ratio-key", default=StatsKeys.contamination_ratio)
    parser.add_argument("--count-key", default=StatsKeys.contamination_ngram_count)
    parser.add_argument("--lowercase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize-whitespace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--budget", type=int, help="Rerank this many shortlist records by one-reference overlap")
    parser.add_argument(
        "--certify-tail",
        action="store_true",
        help="Use the last row as a withheld pooled boundary and verify the reranked queue against it",
    )
    parser.add_argument("--candidate-window", type=int, help="Maximum pooled window for manifest reranking")
    parser.add_argument("--threshold", type=float, help="Pooled rejection threshold for manifest reranking")
    parser.add_argument("--unique-id-key", help="Use at most one shortlist slot per stable record ID")
    parser.add_argument("--payload-column", dest="payload_columns", action="append", help="Include a source column")
    parser.add_argument("--union-payload-columns", action="store_true", help="Align compatible scored shard schemas")
    parser.add_argument("--require-score-provenance", action="store_true")
    parser.add_argument(
        "--require-reference-provenance",
        action="store_true",
        help="Verify every scored row against the supplied reference file and evidence settings.",
    )
    args = parser.parse_args()
    try:
        options = vars(args)
        manifests = options.pop("shard_manifest")
        cohorts = options.pop("cohort_manifests")
        candidates = options.pop("candidates")
        batch = options.pop("batch_candidates")
        certify_tail = options.pop("certify_tail")
        if manifests is not None or cohorts is not None:
            if certify_tail:
                raise ValueError("manifest reranking certifies the boundary automatically")
            if cohorts is not None:
                count = rerank_cohort_manifests(cohorts, **options)
            else:
                count = rerank_review_manifests(manifests, **options)
        else:
            for key in (
                "candidate_window",
                "threshold",
                "unique_id_key",
                "payload_columns",
                "union_payload_columns",
                "require_score_provenance",
                "require_reference_provenance",
            ):
                value = options.pop(key)
                if value is not None and value is not False:
                    raise ValueError(f"{key.replace('_', '-')} requires --shard-manifest or --cohort-manifests")
            if batch is not None:
                count = enrich_reference_evidence_batch(batch, certify_tail=certify_tail, **options)
            else:
                count = enrich_reference_evidence(candidates, certify_tail=certify_tail, **options)
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} records with reference evidence to {args.output}")


if __name__ == "__main__":
    main()
