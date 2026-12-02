"""Evaluate review queues against nonblank whole-text equality with pinned references."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import pyarrow.parquet as pq


ARCHIVE = "597151e63f6f0d08907a8761a8eee42535708b775c015820365b5413fbe73ca9"
WITNESSES = "f0f92d472c1679a83babbc2b65fedaa5dd3e50de952ad92985b161b9743d292a"
ARCHIVED_REFS = [
    "6b98dd19b4b1e2557630a2acf1255832e97c118394e82dbaf3fbd408af3e8d45",
    "66a2e317cb1b13cf703030b927bf917fbde0819ef40d4cf76a991cd2e1a63c5e",
    "3d9805861fa33fb780dbe4a0d78e9aad7e24aa5386880ad5724cace141ae8efc",
    "3d4c6922ecacd6ff6e9a455ae84d3fd7977d3a5c75ce53736f7e924d8cbfb516",
]
SCORING_REFS = [
    "2a4b3ccd80428853583c4dc305a2b5e5b0e0002e8821806ac5e58882893f708c",
    "a4e7594011e4ec508cf5a4594b6ffc9c80295202f1780a48827844432890f69a",
    "1771aa5780cfe529eb28883eea03f213b363ba72f339a1fb613a1338669db730",
]


def require(value, label):
    if not value:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as reader:
        yield from map(json.loads, reader)


def logical_hash(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        )
    return h.hexdigest()


def references(root, pins):
    counts, first, rows = Counter(), {}, 0
    for i, expected in enumerate(pins):
        path = root / f"reference-{i}.jsonl"
        require(sha(path) == expected, f"reference fingerprint differs at index {i}")
        for line, row in enumerate(jsonl(path), 1):
            text = row["text"]
            require(isinstance(text, str), "invalid reference text")
            counts[text] += 1
            if text.strip():
                first.setdefault(text, (i, line))
            rows += 1
    return counts, first, rows


def corpus(paths):
    rows = {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"]):
            for key, text in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                require(
                    isinstance(key, str) and isinstance(text, str) and key not in rows,
                    "invalid corpus ID or text",
                )
                rows[key] = text
    return rows


def audit(a):
    require(
        sha(a.archive_scores) == ARCHIVE and sha(a.witnesses) == WITNESSES,
        "legacy file hash",
    )
    archive = corpus([a.archive_scores])
    old, first, old_rows = references(a.archive_refs, ARCHIVED_REFS)
    new, _, new_rows = references(a.scoring_refs, SCORING_REFS)
    require(
        (old_rows, new_rows, len(archive)) == (61843, 61843, 35189) and old == new,
        "reference text multiplicities or corpus count differ",
    )
    positive = {k for k, text in archive.items() if text.strip() and text in new}
    expected_witnesses = [
        {
            "id": k,
            "suite_index": first[t][0],
            "line_1based": first[t][1],
            "utf8_sha256": hashlib.sha256(t.encode()).hexdigest(),
        }
        for k, t in archive.items()
        if k in positive
    ]
    require(
        expected_witnesses == list(jsonl(a.witnesses)) and len(positive) == 1450,
        "old witness identities, first locations, text digests or order differ",
    )
    negatives = len(archive) - len(positive)
    timing = json.loads((a.queues / "results.json").read_text())
    require(
        timing["measured_pairs"] == 6 and timing["warmup_pairs"] == 1,
        "queue receipt pair count",
    )
    report = {
        "archived_score_file_sha256": ARCHIVE,
        "archived_witnesses_sha256": WITNESSES,
        "archived_reference_sha256": ARCHIVED_REFS,
        "scoring_reference_sha256": SCORING_REFS,
        "references": old_rows,
        "unique_nonblank_reference_texts": len(first),
        "reference_text_multiplicities_sha256": logical_hash(sorted(old.items())),
        "queries": len(archive),
        "by_id_text_sha256": logical_hash(sorted(archive.items())),
        "positive_ids_sha256": logical_hash(sorted(positive)),
        "positive": len(positive),
        "negative": negatives,
        "cli_source_fingerprints_lf": timing["cli_sha256_lf"],
        "layouts": {},
    }
    queues = {}
    for layout in ("source", "partitioned", "interleaved"):
        root = a.queues / layout
        known = timing["workloads"][layout]
        manifest = json.loads((root / "manifest.json").read_text())
        require(manifest == known["manifest"], "manifest differs from timed receipt")
        files = [root / shard["path"] for shard in manifest["shards"]]
        require(
            all(
                sha(p) == s["sha256"]
                for p, s in zip(files, manifest["shards"], strict=True)
            ),
            "score shard fingerprint",
        )
        require(corpus(files) == archive, "ID or full text differs from archive")
        ordered = None
        for mode in ("baseline", "candidate"):
            for pair in range(7):
                path = root / f"queue-{pair}-{mode}.parquet"
                require(
                    sha(path) == known["output_parquet_sha256"],
                    "queue differs from recorded export",
                )
                actual = [
                    (r["id"], r["text"])
                    for r in pq.read_table(path, columns=["id", "text"]).to_pylist()
                ]
                ids = [k for k, _ in actual]
                require(
                    len(ids) == len(set(ids)) == 319
                    and all(archive[k] == t for k, t in actual),
                    "invalid queue payload, uniqueness or budget",
                )
                require(
                    ordered is None or ordered == ids,
                    "queue order differs between runs",
                )
                ordered = ids
        queues[layout] = set(ordered)
        hits = len(queues[layout] & positive)
        report["layouts"][layout] = {
            "verified_exports_per_arm": 7,
            "queue_sha256": known["output_parquet_sha256"],
            "queue_rows": len(ordered),
            "selected_exact": hits,
            "selected_nonexact": len(ordered) - hits,
            "exact_recall": hits / len(positive),
            "exact_precision": hits / len(ordered),
            "nonexact_selection_rate": (len(ordered) - hits) / negatives,
        }
    report["distinct_queue_id_intersections"] = {
        f"{left}/{right}": len(queues[left] & queues[right])
        for left, right in combinations(queues, 2)
    }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "archive_scores",
        "witnesses",
        "archive_refs",
        "scoring_refs",
        "queues",
        "output",
    ):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args), indent=2) + "\n", encoding="utf-8")
