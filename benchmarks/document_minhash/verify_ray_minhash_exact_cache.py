import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
from loguru import logger

sys.path.insert(0, str(Path.cwd()))
from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as minhash

logger.disable("data_juicer")


def capture(op, texts, budget):
    messages = {owner: [] for owner in range(op.union_find_parallel_num)}
    op.union_find_list = [
        SimpleNamespace(add_key_value_pairs=SimpleNamespace(remote=messages[owner].extend))
        for owner in range(op.union_find_parallel_num)
    ]
    with (
        patch.object(minhash, "_MINHASH_SIGNATURE_CACHE_BYTES", budget),
        patch.object(minhash, "_minhash_values_from_tokens", wraps=minhash._minhash_values_from_tokens) as compute,
        patch.object(minhash, "ray", SimpleNamespace(get=lambda refs: refs)),
    ):
        op.calc_minhash(pa.array(texts), range(len(texts)))
    return messages, compute.call_count


def check(tokenization, lowercase, ignore_pattern, texts, budget, expected_calls=None):
    op = minhash.RayBTSMinhashDeduplicator(
        tokenization=tokenization,
        lowercase=lowercase,
        ignore_pattern=ignore_pattern,
        window_size=2,
        num_permutations=16,
        num_bands=4,
        num_rows_per_band=4,
    )
    op.union_find_parallel_num = 4
    op.empty_hash_value = bytes(4) + np.full(op.num_rows_per_band, minhash.MAX_HASH, dtype=np.uint32).tobytes()
    op.empty_hash_table_id = int(minhash.MAX_HASH) % op.union_find_parallel_num
    original, original_calls = capture(op, texts, 0)
    candidate, candidate_calls = capture(op, texts, budget)
    assert original == candidate, (tokenization, lowercase, ignore_pattern, budget)
    assert candidate_calls <= original_calls
    if expected_calls is not None:
        assert (original_calls, candidate_calls) == expected_calls
    packets = {str(owner): [(key.hex(), uid) for key, uid in values] for owner, values in candidate.items()}
    return {
        "tokenization": tokenization,
        "lowercase": lowercase,
        "ignore_pattern": ignore_pattern,
        "budget_bytes": budget,
        "text_count": len(texts),
        "uncached_hash_calls": original_calls,
        "cached_hash_calls": candidate_calls,
        "band_messages": sum(map(len, candidate.values())),
        "ordered_message_digest": hashlib.sha256(json.dumps(packets, sort_keys=True).encode()).hexdigest(),
    }


samples = (
    [
        "HELLO 世界 [42] café",
        "quiet text here",
        "hello 世界 [77] café",
        "quiet text here",
        "",
        "!",
        "你好，世界！",
        "你好，世界！",
        "Straße Straße",
        "STRASSE STRASSE",
    ]
    + [f"unique text {index}" for index in range(80)]
    + ["quiet text here", "你好，世界！"]
)
results = [
    check(mode, lowercase, ignore, samples, budget)
    for mode in ("character", "space", "punctuation")
    for lowercase in (False, True)
    for ignore in (None, r"\[[0-9]+\]")
    for budget in (512, minhash._MINHASH_SIGNATURE_CACHE_BYTES)
]
oversized = "界" * 2_200_000 + " end"
assert sys.getsizeof(oversized) > minhash._MINHASH_SIGNATURE_CACHE_BYTES
results.append(
    check(
        "space",
        False,
        None,
        [oversized, "quiet text", oversized, "quiet text"],
        minhash._MINHASH_SIGNATURE_CACHE_BYTES,
        (4, 3),
    )
)
print(json.dumps({"cases": results, "oversized_text_object_bytes": sys.getsizeof(oversized)}, indent=2))
