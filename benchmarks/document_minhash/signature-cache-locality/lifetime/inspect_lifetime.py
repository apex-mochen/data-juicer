"""Measure live Python shingle references, without starting Ray or timing CPU throughput."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
from types import SimpleNamespace
import weakref
from unittest.mock import patch

import pyarrow as pa


def track(module, texts):
    op = module.RayBTSMinhashDeduplicator(
        tokenization="character",
        lowercase=True,
        window_size=9,
        num_permutations=16,
        num_bands=4,
        num_rows_per_band=4,
    )
    op.union_find_parallel_num = 1
    tokenizer = op.tokenization_func
    original = module._minhash_values_from_tokens
    token_sets, arrays, during_tokenize, at_sink = [], [], [], []
    counts = []
    h = hashlib.sha256()

    def live_sets():
        return sum(size for ref, size in token_sets if ref() is not None)

    def tokenize(text):
        tokens = tokenizer(text)
        size = sys.getsizeof(tokens) + sum(sys.getsizeof(item) for item in tokens)
        token_sets.append((weakref.ref(tokens), size))
        during_tokenize.append(live_sets())
        counts.append((len(tokens), size))
        return tokens

    def compute(*args, **kwargs):
        result = original(*args, **kwargs)
        arrays.append(weakref.ref(result))
        return result

    def sink(records):
        gc.collect()
        at_sink.append(
            {
                "shingle_bytes": live_sets(),
                "live_signatures": sum(ref() is not None for ref in arrays),
            }
        )
        for band, uid in records:
            h.update(band + uid.to_bytes(8, "little"))

    op.tokenization_func = tokenize
    op.union_find_list = [
        SimpleNamespace(add_key_value_pairs=SimpleNamespace(remote=sink))
    ]
    with patch.object(module, "_minhash_values_from_tokens", compute), patch("ray.get"):
        op.calc_minhash(pa.array(texts), range(len(texts)))
    return {
        "token_set_sizes": counts,
        "live_shingle_bytes_before_tokenizer_returns": during_tokenize,
        "at_actor_send": at_sink,
        "ordered_bands_uid_sha256": h.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Data-Juicer source checkout")
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=228)
    args = parser.parse_args()
    if args.length < 9:
        parser.error("length must allow at least one nine-character shingle")
    root = args.checkout.resolve()
    sys.path.insert(0, str(root))
    import data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator as module

    source = Path(module.__file__).resolve()
    if not source.is_relative_to(root):
        parser.error("Data-Juicer was imported from another checkout")
    rng = random.Random(args.seed)
    docs = ["".join(rng.choices("abcdefghijk", k=args.length)) for _ in range(2)]
    result = track(module, [*docs, docs[0].upper(), docs[1]])
    result.update(
        {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "source_sha256_lf": hashlib.sha256(
                source.read_text(encoding="utf-8").encode()
            ).hexdigest(),
            "document_length": args.length,
            "seed": args.seed,
        }
    )
    args.output.write_text(json.dumps(result, indent=2) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
