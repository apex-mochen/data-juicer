"""Split provable whole-document copies from the remaining ranked review work."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def records(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def evaluate(args):
    if args.budget < 1:
        raise ValueError("budget must be positive")
    refs = {}
    ref_rows = 0
    for suite, path in enumerate(args.references):
        with path.open(encoding="utf-8") as stream:
            for line, value in enumerate(stream, start=1):
                text = json.loads(value)["text"]
                if not isinstance(text, str):
                    raise ValueError(f"Expected text in reference {suite}, line {line}")
                # Blank documents are outside the exact-copy policy.
                if text.strip():
                    refs.setdefault(text, (suite, line))
                ref_rows += 1

    exact = {}
    domains = {}
    for sample in records(args.scores, ["id", "domain", "text"]):
        key, text = sample["id"], sample["text"]
        if key is None or key in domains or not isinstance(text, str):
            raise ValueError("Expected unique non-null corpus IDs and string text")
        domains[key] = sample["domain"]
        witness = refs.get(text)
        if witness is not None:
            exact[key] = {
                "id": key,
                "suite_index": witness[0],
                "line_1based": witness[1],
                "utf8_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }

    ranked = [row["id"] for row in records(args.ranked, ["id"])]
    old_queue = [row["id"] for row in records(args.budget_queue, ["id"])]
    if len(set(ranked)) != len(ranked) or not set(ranked).issubset(domains):
        raise ValueError("The ranked input must contain unique known corpus IDs")
    if old_queue != ranked[: args.budget]:
        raise ValueError("The budgeted queue must match the prefix of the ranking")

    pending = []
    for rank, key in enumerate(ranked, start=1):
        if key not in exact:
            pending.append({"id": key, "original_rank": rank})
            if len(pending) == args.budget:
                break

    args.output.mkdir(parents=True, exist_ok=False)
    witness_path = args.output / "witnesses.jsonl"
    review_path = args.output / "review.jsonl"
    write_jsonl(witness_path, exact.values())
    write_jsonl(review_path, pending)
    report = {
        "scored_rows": len(domains),
        "reference_rows": ref_rows,
        "unique_nonblank_reference_texts": len(refs),
        "ranked_candidates": len(ranked),
        "review_budget": args.budget,
        "full_text_matches": len(exact),
        "matches_by_domain": dict(sorted(Counter(domains[key] for key in exact).items())),
        "matches_in_ranked_candidates": sum(key in exact for key in ranked),
        "matches_in_original_budget": sum(key in exact for key in old_queue),
        "pending_review_rows": len(pending),
        "new_review_ids": len({row["id"] for row in pending}.difference(old_queue)),
        "last_original_rank_examined_for_full_budget": pending[-1]["original_rank"]
        if len(pending) == args.budget else None,
        "sha256": {
            "scored": file_digest(args.scores),
            "references": [file_digest(path) for path in args.references],
            "ranked": file_digest(args.ranked),
            "original_queue": file_digest(args.budget_queue),
            "witnesses": file_digest(witness_path),
            "review": file_digest(review_path),
        },
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True, help="Ordered JSONL suites")
    parser.add_argument("--ranked", type=Path, required=True, help="Complete eligible ranking")
    parser.add_argument("--budget-queue", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the handoff")
    evaluate(parser.parse_args())
