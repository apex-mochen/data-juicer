"""Independently verify the replay from Parquet, worker logs and exported JSONL."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode()


def check(root):
    report = json.loads((root / "results.json").read_text(encoding="utf-8"))
    fixture = root / "inputs"
    reference = (fixture / "expected.jsonl").read_bytes()
    samples = {}
    for layout, parts in report["shards"].items():
        corpus = []
        for part in parts:
            p = fixture / layout / part["file"]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == part["sha256"]
            corpus.extend(pq.read_table(p).to_pylist())
        ordered = sorted(corpus, key=lambda row: row["__dj__uid"])
        assert [r["__dj__uid"] for r in ordered] == list(range(576))
        corpus_hash = hashlib.sha256(b"".join(map(encode, ordered))).hexdigest()
        assert corpus_hash == report["inputs"]["ordered_by_uid_sha256"]
        representatives = {}
        for row in corpus:
            representatives.setdefault(
                row["text"].lower(), {k: v for k, v in row.items() if k != "__dj__uid"}
            )
        assert (
            len(representatives) == 144
            and b"".join(map(encode, representatives.values())) == reference
        )
        text = {r["__dj__uid"]: r["text"].lower() for r in corpus}
        sessions = [
            r for r in report["runs"] + report["diagnostics"] if r["layout"] == layout
        ]
        for run in sessions:
            stage = "diag" if run["round"] is None else f"r{run['round']}"
            folder = root / f"{stage}-{layout}-{run['arm']}"
            assert (folder / "retained.jsonl").read_bytes() == reference
            assert hashlib.sha256(reference).hexdigest() == run["export_sha256"]
            visits = []
            calls = []
            for logfile in folder.glob("ray/session_[0-9]*/logs/worker-*.out"):
                for line in logfile.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    if line.startswith("LOCALITY_CALL "):
                        event = json.loads(line.split(" ", 1)[1])
                        ids = event["uids"]
                        signature = hashlib.sha256(encode(ids)).hexdigest()
                        batch = next(
                            b for b in run["batches"] if b["uid_sha256"] == signature
                        )
                        keys = len({text[uid] for uid in ids})
                        assert (
                            len(ids) == batch["rows"] == 144
                            and keys == batch["unique_keys"]
                        )
                        calls.append((keys, event["tokenizer_calls"]))
                        visits.extend(ids)
            assert len(calls) == 4 and sorted(visits) == list(range(576))
            if stage == "diag":
                misses = sum(c[1] for c in calls)
                assert misses == (
                    576 if run["arm"] == "main" else sum(c[0] for c in calls)
                )
            else:
                assert all(c[1] is None for c in calls)
        samples[layout] = {
            arm: sorted(
                [r for r in sessions if r["arm"] == arm and r["round"] is not None],
                key=lambda r: r["round"],
            )
            for arm in ("main", "reuse")
        }
    assert Counter((r["layout"], r["arm"]) for r in report["diagnostics"]) == {
        (layout, arm): 1 for layout in samples for arm in ("main", "reuse")
    }
    for layout, arms in samples.items():
        main, reuse = arms["main"], arms["reuse"]
        assert len(main) == len(reuse) >= 2
        assert [r["round"] for r in main] == [r["round"] for r in reuse]
        for name, group in arms.items():
            print(
                layout,
                name,
                "seconds",
                [round(r["seconds"], 3) for r in group],
                "median rows/s, MinHash s, peak RSS MiB",
                *(
                    round(median(r[key] for r in group), 3)
                    for key in (
                        "rows_per_second",
                        "minhash_seconds",
                        "sampled_peak_rss_mib",
                    )
                ),
            )
        print(
            "paired throughput gains (%)",
            [
                round((a["seconds"] / b["seconds"] - 1) * 100, 2)
                for a, b in zip(main, reuse)
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    check(parser.parse_args().output_dir)
