"""Apply the SentencePiece fix and the shingle batching follow-up to frozen main."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pyarrow.parquet as pq
import sentencepiece as spm

MAIN = "3ce7b1272c3d4434daeaece47e0f6f7e3bc271d4"
FIX = "d020538d50320f13b5a83b24031a21ea1ea9499c"
MEMORY = "91d698516f7423e8119bf550d6af105a8cfe1a22"
OPERATOR = Path("data_juicer/ops/deduplicator/ray_bts_minhash_cpp_deduplicator.py")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "main", type=Path, help="Frozen main checkout, with its minhash.pyd built"
    )
    parser.add_argument(
        "tokenizer_build",
        type=Path,
        help="Checkout with the #1305 tokenize.pyx and its built tokenize.pyd",
    )
    parser.add_argument(
        "cc_news",
        type=Path,
        help="Prepared CC-News Parquet used by the LSH crossover replay",
    )
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.main, text=True
        ).strip()
        == MAIN
    )
    args.work.mkdir()
    before = args.work / "before"
    after = args.work / "after"
    shutil.copytree(
        args.main,
        before,
        ignore=shutil.ignore_patterns(".git", ".coverage*", "*.pyd", "__pycache__"),
    )
    patch = subprocess.check_output(
        ["git", "diff", "--binary", f"{FIX}^2", FIX], cwd=args.main
    )
    subprocess.run(
        ["git", "apply", "--check", "-"], input=patch, cwd=before, check=True
    )
    subprocess.run(["git", "apply", "-"], input=patch, cwd=before, check=True)
    ext = OPERATOR.parent
    assert (before / ext / "tokenize.pyx").read_text(encoding="utf8") == (
        args.tokenizer_build / ext / "tokenize.pyx"
    ).read_text(encoding="utf8")
    shutil.copyfile(args.main / ext / "minhash.pyd", before / ext / "minhash.pyd")
    shutil.copyfile(
        args.tokenizer_build / ext / "tokenize.pyd", before / ext / "tokenize.pyd"
    )
    shutil.copytree(before, after)
    patch = Path(__file__).with_name("integration.patch")
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=after, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=after, check=True)
    examples = (
        next(
            pq.ParquetFile(args.cc_news).iter_batches(batch_size=256, columns=["text"])
        )
        .column(0)
        .to_pylist()
    )
    model = args.work / "cc-news.model"
    with model.open("wb") as output:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(examples),
            model_writer=output,
            model_type="unigram",
            vocab_size=512,
            character_coverage=1.0,
            shuffle_input_sentence=False,
            num_threads=1,
            hard_vocab_limit=False,
            max_sentence_length=16384,
        )
    receipt = dict(
        main=MAIN,
        fix_1305=FIX,
        memory_1330=MEMORY,
        model_sha256=digest(model),
        tokenizer_training_input_sha256=digest(args.cc_news),
        train_rows=len(examples),
        binary_sha256={
            name: digest(before / ext / name)
            for name in ("minhash.pyd", "tokenize.pyd")
        },
        operator_sha256={
            tag: digest(root / OPERATOR)
            for tag, root in (("before", before), ("after", after))
        },
    )
    (args.work / "setup.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
