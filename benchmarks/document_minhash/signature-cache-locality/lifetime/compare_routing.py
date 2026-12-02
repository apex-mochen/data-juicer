"""Compare complete ordered band messages and tokenizer calls using two source checkouts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa


COLLISION = ("00000897", "00007bbc")
TEXTS = [
    COLLISION[0],
    COLLISION[0],
    COLLISION[1],
    "",
    "İSTANBUL",
    "i\u0307stanbul",
    "文" * 8,
    "🌐" * 8,
    "e\u0301" * 4,
    "é" * 8,
    "!",
    COLLISION[0],
    COLLISION[0],
    COLLISION[1],
    COLLISION[1],
    "",
    "",
    "END",
]


def capture(module, op, texts, block_rows, cap):
    records = [[] for _ in range(3)]
    op.union_find_list = [
        SimpleNamespace(add_key_value_pairs=SimpleNamespace(remote=target.extend))
        for target in records
    ]
    tokenize = op.tokenization_func
    calls = []

    def track(text):
        calls.append(text)
        return tokenize(text)

    with (
        patch.object(op, "tokenization_func", track),
        patch.object(module, "_MINHASH_SIGNATURE_CACHE_BYTES", cap),
        patch("ray.get"),
    ):
        for start in range(0, len(texts), block_rows):
            part = texts.slice(start, block_rows)
            op.calc_minhash(part, range(start, start + len(part)))
    return {
        "records": [[(key.hex(), uid) for key, uid in target] for target in records],
        "tokenized": calls,
    }


def run_one(checkout):
    checkout = checkout.resolve()
    sys.path.insert(0, str(checkout))
    from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as module

    source = Path(module.__file__).resolve()
    if not source.is_relative_to(checkout):
        raise ValueError("Data-Juicer was imported from another checkout")
    if [module.sha1_hash32(word.encode()) for word in COLLISION] != [1243655727] * 2:
        raise ValueError("The fixture requires the operator's SHA-1-based 32-bit hash")
    texts = pa.chunked_array([TEXTS[:5], TEXTS[5:11], TEXTS[11:]])
    cases = []
    for mode in ("character", "space", "punctuation"):
        op = module.RayBTSMinhashDeduplicator(
            tokenization=mode,
            window_size=8 if mode == "character" else 1,
            num_permutations=16,
            num_bands=4,
            num_rows_per_band=4,
            ignore_pattern="[!]",
        )
        op.union_find_parallel_num = 3
        op.empty_hash_table_id = 0
        op.empty_hash_value = (
            bytes(4) + np.full(4, np.iinfo(np.uint32).max, dtype=np.uint32).tobytes()
        )
        oracle = capture(module, op, texts, len(texts), 0)["records"]
        for block in (1, 2, 5, 18):
            for budget in (0, 240, 4 << 20):
                result = capture(module, op, texts, block, budget)
                if result["records"] != oracle:
                    raise AssertionError(
                        f"Band routing changed for {mode=}, {block=}, {budget=}"
                    )
                if (mode, block, budget) == ("character", len(texts), 4 << 20):
                    keys = [
                        [
                            (actor, key)
                            for actor, pairs in enumerate(oracle)
                            for key, uid in pairs
                            if uid == row
                        ]
                        for row in (0, 2)
                    ]
                    if keys[0] != keys[1] or not all(
                        word in result["tokenized"] for word in COLLISION
                    ):
                        raise AssertionError(
                            "Expected independent misses for distinct texts with identical signatures"
                        )
                cases.append(
                    {"mode": mode, "block_rows": block, "cache_bytes": budget, **result}
                )
    return {
        "source_sha256_lf": hashlib.sha256(
            source.read_text(encoding="utf-8").encode()
        ).hexdigest(),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        args.after.write_text(json.dumps(run_one(args.before)), encoding="utf-8")
        return
    if args.output is None:
        parser.error("pass the path for the comparison output")
    with TemporaryDirectory() as tmp:
        results = []
        for index, checkout in enumerate((args.before, args.after)):
            packet = Path(tmp) / f"revision-{index}.json"
            subprocess.run(
                [sys.executable, __file__, "--worker", checkout, packet], check=True
            )
            results.append(json.loads(packet.read_text(encoding="utf-8")))
    before, after = results
    if before["cases"] != after["cases"]:
        raise AssertionError(
            "The revisions produced different routed band messages or tokenization calls"
        )
    cases = before["cases"]
    output = {
        "before_source_sha256_lf": before["source_sha256_lf"],
        "after_source_sha256_lf": after["source_sha256_lf"],
        "matched_cases": len(cases),
        "input_rows": len(TEXTS),
        "token_collision": {"strings": list(COLLISION), "sha1_hash32": 1243655727},
        "character_tokenizer_calls_with_4MiB_by_block": {
            case["block_rows"]: len(case["tokenized"])
            for case in cases
            if case["mode"] == "character" and case["cache_bytes"] == 4 << 20
        },
        "ordered_case_matrix_sha256": hashlib.sha256(
            json.dumps(
                cases, ensure_ascii=True, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
