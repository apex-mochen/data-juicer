"""Measure held-out byte loss after training on equal-sized byte-token budgets."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch import nn

CONTEXT = 96
BATCH = 8
STEPS = 160
EVAL_BLOCKS = 192
WIDTH = 48
SEEDS = (13, 29, 53)


class TinyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, 0.0, batch_first=True, norm_first=True),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256))
        self.register_buffer("causal", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1))
        self.register_buffer("position", torch.arange(CONTEXT))

    def forward(self, x):
        x = self.embedding(x) + self.positions(self.position)
        return self.head(self.blocks(x, mask=self.causal, is_causal=True))


def corpus(path):
    table = pq.read_table(path, columns=["id", "text"])
    ids = set(table["id"].to_pylist())
    encoded = "\n\n".join(table["text"].to_pylist()).encode("utf-8")
    data = torch.frombuffer(bytearray(encoded), dtype=torch.uint8)
    return ids, data, hashlib.sha256(encoded).hexdigest()


def sample_windows(data, count, generator):
    start = torch.randint(len(data) - CONTEXT, (count, 1), generator=generator)
    return data[start + torch.arange(CONTEXT + 1)].long()


def loss(model, windows):
    logits = model(windows[:, :-1])
    return nn.functional.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))


def train(data, evaluation, seed, steps):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    started = perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        error = loss(model, sample_windows(data, BATCH, generator))
        error.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        eval_loss = statistics.mean(loss(model, batch).item() for batch in evaluation.split(BATCH))
    return {
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_byte_tokens": BATCH * CONTEXT * steps,
        "evaluated_byte_tokens": CONTEXT * len(evaluation),
        "held_out_nats_per_byte": eval_loss,
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--eval-blocks", type=int, default=EVAL_BLOCKS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    heldout_ids, heldout, heldout_hash = corpus(args.holdout)
    before_ids, baseline, baseline_hash = corpus(args.baseline)
    after_ids, quality, quality_hash = corpus(args.quality)
    assert before_ids == after_ids
    assert not before_ids & heldout_ids
    evaluation = sample_windows(heldout, args.eval_blocks, torch.Generator().manual_seed(872))
    results = {"baseline": [], "quality": []}
    for pos, seed in enumerate(SEEDS):
        arms = (("baseline", baseline), ("quality", quality))
        for label, tokens in reversed(arms) if pos % 2 else arms:
            entry = train(tokens, evaluation, seed, args.steps)
            results[label].append(entry)
            print(label, json.dumps(entry), flush=True)
    receipt = {
        "torch": torch.__version__,
        "corpus_sha256": {"baseline": baseline_hash, "quality": quality_hash, "holdout": heldout_hash},
        "paired_runs": results,
        "quality_minus_baseline_nats_per_byte": [
            a["held_out_nats_per_byte"] - b["held_out_nats_per_byte"]
            for b, a in zip(results["baseline"], results["quality"])
        ],
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
