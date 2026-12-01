"""Rebuild exact-copy witnesses and the review queue using SQLite BINARY joins."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=2048):
        yield from zip(*(col.to_pylist() for col in batch.columns))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Mismatch in {label}")


def build_witnesses(db, scores, refs):
    db.executescript("""
        CREATE TABLE corpus (id NOT NULL UNIQUE, domain TEXT, text TEXT COLLATE BINARY NOT NULL);
        CREATE TABLE refs (suite INTEGER, line INTEGER, text TEXT COLLATE BINARY NOT NULL);
    """)
    db.executemany("INSERT INTO corpus VALUES (?, ?, ?)", parquet_rows(scores, ["id", "domain", "text"]))
    for index, path in enumerate(refs):
        db.executemany(
            "INSERT INTO refs VALUES (?, ?, ?)",
            ((index, line, row["text"]) for line, row in enumerate(jsonl(path), 1)),
        )
    db.create_function("nonblank", 1, lambda text: bool(text.strip()))
    db.create_function("text_sha", 1, lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest())
    db.executescript("""
        CREATE TABLE first_refs AS
        SELECT suite, line, text FROM (
            SELECT *, row_number() OVER (PARTITION BY text COLLATE BINARY ORDER BY suite, line) AS seq
            FROM refs WHERE nonblank(text)
        ) WHERE seq = 1;
        CREATE UNIQUE INDEX first_text ON first_refs(text COLLATE BINARY);
        CREATE TABLE hits AS
        SELECT corpus.rowid AS source_order, id, domain, suite AS suite_index,
               line AS line_1based, text_sha(first_refs.text) AS utf8_sha256
        FROM corpus JOIN first_refs ON corpus.text = first_refs.text COLLATE BINARY;
        CREATE UNIQUE INDEX hit_id ON hits(id);
        CREATE TABLE ranks (label TEXT, rank INTEGER, id NOT NULL REFERENCES corpus(id),
                            PRIMARY KEY (label, rank), UNIQUE (label, id));
    """)


def inspect(db, case, budget, common, refs_hash, scores_hash):
    label, ranked, original_queue, directory = case
    ranked, original_queue, directory = map(Path, (ranked, original_queue, directory))
    db.executemany(
        "INSERT INTO ranks VALUES (?, ?, ?)",
        ((label, rank, key) for rank, (key,) in enumerate(parquet_rows(ranked, ["id"]), 1)),
    )
    prefix = list(db.execute("SELECT id FROM ranks WHERE label=? ORDER BY rank LIMIT ?", (label, budget)))
    equal([row[0] for row in prefix], [key for (key,) in parquet_rows(original_queue, ["id"])], label + " input prefix")
    expected_review = [dict(row) for row in db.execute("""
        SELECT ranks.id, rank AS original_rank FROM ranks LEFT JOIN hits ON hits.id = ranks.id
        WHERE label = ? AND hits.id IS NULL ORDER BY rank LIMIT ?
    """, (label, budget))]
    witness_file = directory / "witnesses.jsonl"
    review_file = directory / "review.jsonl"
    expected_witnesses = [dict(row) for row in db.execute(
        "SELECT id, suite_index, line_1based, utf8_sha256 FROM hits ORDER BY source_order"
    )]
    equal(list(jsonl(witness_file)), expected_witnesses, label + " witness coordinates/digest/order")
    equal(list(jsonl(review_file)), expected_review, label + " review IDs and original ranks")
    candidate_count, hit_count, head_hits = db.execute("""
        SELECT count(*), count(hits.id), count(CASE WHEN rank <= ? THEN hits.id END)
        FROM ranks LEFT JOIN hits ON hits.id = ranks.id WHERE label = ?
    """, (budget, label)).fetchone()
    report = {
        **common, "ranked_candidates": candidate_count, "review_budget": budget,
        "matches_in_ranked_candidates": hit_count, "matches_in_original_budget": head_hits,
        "pending_review_rows": len(expected_review),
        "new_review_ids": sum(row["original_rank"] > budget for row in expected_review),
        "last_original_rank_examined_for_full_budget": (
            expected_review[-1]["original_rank"] if len(expected_review) == budget else None
        ),
        "sha256": {"scored": scores_hash, "references": refs_hash, "ranked": sha256(ranked),
                   "original_queue": sha256(original_queue), "witnesses": sha256(witness_file),
                   "review": sha256(review_file)},
    }
    equal(json.loads((directory / "summary.json").read_text(encoding="utf-8")), report, label + " summary")
    return report


def only_in(db, left, right):
    rows = db.execute("""
        WITH difference AS (
            SELECT id FROM ranks WHERE label = ? EXCEPT SELECT id FROM ranks WHERE label = ?
        )
        SELECT corpus.domain, count(*) AS rows, count(hits.id) AS exact_matches
        FROM difference JOIN corpus USING (id) LEFT JOIN hits ON hits.id = difference.id
        GROUP BY corpus.domain ORDER BY corpus.domain
    """, (left, right))
    return [dict(row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("LABEL", "RANKED_PARQUET", "BUDGET_PARQUET", "HANDOFF_DIR"))
    parser.add_argument("--budget", type=int, default=319)
    args = parser.parse_args()
    labels = [case[0] for case in args.case]
    if len(set(labels)) != len(labels) or args.budget < 1:
        parser.error("use distinct case labels and a positive budget")
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        build_witnesses(db, args.scores, args.references)
        common = dict(db.execute("""
            SELECT (SELECT count(*) FROM corpus) AS scored_rows, (SELECT count(*) FROM refs) AS reference_rows,
                   (SELECT count(*) FROM first_refs) AS unique_nonblank_reference_texts,
                   (SELECT count(*) FROM hits) AS full_text_matches
        """).fetchone())
        common["matches_by_domain"] = dict(db.execute("SELECT domain, count(*) FROM hits GROUP BY domain"))
        refs_hash = [sha256(path) for path in args.references]
        scores_hash = sha256(args.scores)
        reports = {case[0]: inspect(db, case, args.budget, common, refs_hash, scores_hash) for case in args.case}
        differences = []
        for a, b in combinations(labels, 2):
            for left, right in ((a, b), (b, a)):
                differences.append({"only_in": left, "compared_with": right, "by_domain": only_in(db, left, right)})
    print(json.dumps({"verified": reports, "ranking_differences": differences}, indent=2))


if __name__ == "__main__":
    main()
