"""Rebuild and verify a fixed-window contamination review on two public books."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


BOOKS = {
    "1342": (
        "GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt",
        "48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163",
    ),
    "2701": (
        "GITenberg/Moby-Dick--Or-The-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt",
        "baf9b04fcf6e0008f30eaaa6697277751448c1070b20175e0082f28cbb161fd3",
    ),
}
NGRAM, BUDGET = 13, 319
STATS, RATIO, COUNT = "__dj__stats__", "contamination_ratio", "contamination_ngram_count"
EVIDENCE = pa.struct(
    [("reference_line", pa.int64()), ("matching_ngram_count", pa.int64()), ("overlap_ratio", pa.float64())]
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def windows(text):
    return (text[i : i + NGRAM] for i in range(len(text) - NGRAM + 1))


def fetch(work):
    books = []
    for key, (source, expected) in BOOKS.items():
        path = work / (key + ".txt")
        if not path.exists():
            with urllib.request.urlopen("https://raw.githubusercontent.com/" + source, timeout=90) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        if sha(data) != expected:
            raise ValueError(f"source SHA-256 differs for {key}")
        books.append(data.decode("utf-8-sig"))
    return books


def make_candidates(books):
    rng = random.Random(1286)
    books = [normalize(book) for book in books]

    def excerpt(book):
        length = rng.randint(64, 184)
        start = rng.randrange(0, len(book) - length)
        return book[start : start + length]

    rows = []
    for i in range(640):
        a, b = i % 2, 1 - i % 2
        text = excerpt(books[a])
        kind = ("excerpt", "splice", "partial", "nonmatch")[i // 2 % 4]
        noise = f"⟦{rng.getrandbits(360):090x}⟧"
        if kind == "splice":
            text += " ⁂ " + excerpt(books[b])
        elif kind == "partial":
            text += noise
        elif kind == "nonmatch":
            text = noise
        rows.append({"id": i, "kind": kind, "text": text})
    rng.shuffle(rows)
    return rows


def prepare(work, scenario, books, rows):
    folder = work / scenario
    folder.mkdir(exist_ok=True)
    records = (
        books
        if scenario == "long"
        else [book[i : i + 2048] for book in books for i in range(0, len(book), 2048)]
    )
    refs = folder / "reference.jsonl"
    with refs.open("wb") as stream:
        for index, record in enumerate(records):
            if index:
                stream.write(b"\n")  # Physical source line IDs include blank lines.
            stream.write((json.dumps({"text": record}, ensure_ascii=False) + "\n").encode())
    queries = [set(windows(normalize(row["text"]))) for row in rows]
    needed = set.union(*queries)
    hits = [needed.intersection(windows(normalize(record))) for record in records]
    pooled = set.union(*hits)
    scores, evidence = [], []
    for query in queries:
        overlaps = [len(query & found) for found in hits]
        best = max(overlaps)
        count = len(pooled & query)
        scores.append({RATIO: count / len(query), COUNT: count})
        evidence.append(
            {
                "reference_line": 1 + 2 * overlaps.index(best) if best else None,
                "matching_ngram_count": best,
                "overlap_ratio": best / len(query),
            }
        )
    by_pool = sorted(range(len(rows)), key=lambda i: (-scores[i][RATIO], -scores[i][COUNT]))
    candidates = pa.Table.from_pylist(
        [dict(rows[i], **{STATS: scores[i]}) for i in by_pool]
    ).replace_schema_metadata({b"fixture": b"gitenberg-book-review-v1"})
    pq.write_table(candidates, folder / "scored.parquet", row_group_size=67)
    metadata = dict(candidates.schema.metadata)
    metadata[b"reference_evidence"] = json.dumps(
        dict(
            sha256=sha(refs.read_bytes()),
            char_ngram=NGRAM,
            lowercase=True,
            normalize_whitespace=True,
            reference_text_key="text",
            certified_against_tail=False,
            certified_candidate_window=None,
        ),
        sort_keys=True,
    ).encode()
    full = candidates.append_column(
        "reference_evidence", pa.array([evidence[i] for i in by_pool], type=EVIDENCE)
    )
    full = full.replace_schema_metadata(metadata)
    pq.write_table(full, folder / "expected-full.parquet")
    ranked = sorted(
        range(len(rows)),
        key=lambda j: (-evidence[by_pool[j]]["overlap_ratio"], -evidence[by_pool[j]]["matching_ngram_count"]),
    )
    expected = full.take(ranked[:BUDGET])
    pq.write_table(expected, folder / "expected-queue.parquet")
    return dict(
        reference_rows=len(records),
        max_normalized_reference_chars=max(len(normalize(x)) for x in records),
        reference_sha256=sha(refs.read_bytes()),
        candidate_rows=len(rows),
        candidate_types=dict(Counter(r["kind"] for r in rows)),
        shortlist_ids_sha256=sha(json.dumps(candidates["id"].to_pylist()).encode()),
        queue_types=dict(Counter(expected["kind"].to_pylist())),
        queue_ids_sha256=sha(json.dumps(expected["id"].to_pylist()).encode()),
    )


def win_peak(process):
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("faults", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t),
            ("working_set", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 6),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(int(process._handle)), ctypes.byref(counters), counters.cb
    )
    if not ok or not counters.peak_working_set:
        raise RuntimeError("Windows peak working set unavailable")
    return counters.peak_working_set


def run(tree, folder, budget):
    dest = folder / "actual.parquet"
    args = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--candidates",
        str(folder / "scored.parquet"),
        "--reference",
        str(folder / "reference.jsonl"),
        "--output",
        str(dest),
    ]
    if budget:
        args.extend(["--budget", str(budget)])
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([str(tree), os.environ.get("PYTHONPATH", "")]),
    )
    start = time.perf_counter()
    with (folder / "stderr.log").open("wb") as log:
        with subprocess.Popen(args, cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=log) as proc:
            proc_handle = psutil.Process(proc.pid)
            sampled = 0
            while proc.poll() is None:
                if os.name != "nt":
                    try:
                        sampled = max(sampled, proc_handle.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                try:
                    proc.wait(timeout=0.025)
                except subprocess.TimeoutExpired:
                    pass
            elapsed = time.perf_counter() - start
            peak = win_peak(proc) if os.name == "nt" else sampled
        if proc.returncode:
            raise RuntimeError((folder / "stderr.log").read_text(errors="replace"))
    actual = pq.read_table(dest)
    oracle = pq.read_table(folder / ("expected-queue.parquet" if budget else "expected-full.parquet"))
    if not actual.equals(oracle, check_metadata=True):
        raise AssertionError(f"output content, order, schema or metadata mismatch: {dest}")
    return dict(
        seconds=elapsed,
        peak_rss_bytes=peak,
        output_rows=actual.num_rows,
        output_parquet_sha256=sha(dest.read_bytes()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    trees = {name: getattr(args, name).resolve() for name in ("before", "after")}
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    books = fetch(work)
    rows = make_candidates(books)
    results = dict(
        python=platform.python_version(),
        pyarrow=pa.__version__,
        system=platform.platform(),
        budget=BUDGET,
        peak_metric="Windows lifetime peak working set" if os.name == "nt" else "sampled RSS (25 ms)",
        source_sha256={k: v[1] for k, v in BOOKS.items()},
        commits={
            k: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=t, text=True).strip()
            for k, t in trees.items()
        },
        scenarios={},
    )
    for scene in ("long", "short"):
        results["scenarios"][scene] = prepare(work, scene, books, rows)
    if args.prepare_only:
        return
    for scene, result in results["scenarios"].items():
        folder = work / scene
        result["full_shortlist_checks"] = {
            arm: run(tree, folder, None)["output_parquet_sha256"] for arm, tree in trees.items()
        }
        raw = result["pairs"] = []
        for pair in range(args.pairs):
            order = ("before", "after") if pair % 2 == 0 else ("after", "before")
            current = {arm: run(trees[arm], folder, BUDGET) for arm in order}
            raw.append(current)
            print(scene, pair + 1, current, flush=True)
        for arm in trees:
            times = [row[arm]["seconds"] for row in raw]
            peaks = [row[arm]["peak_rss_bytes"] for row in raw]
            result[arm] = dict(
                median_seconds=statistics.median(times),
                candidates_per_second=len(rows) / statistics.median(times),
                median_peak_mib=statistics.median(peaks) / 2**20,
            )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
