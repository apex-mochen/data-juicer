"""Measure CPU Ray MinHash signature reuse as repeated records cross read blocks."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


FIXTURE_SHA = "9896f3d2e85d290f8a81a7409c545bd6aa6cff41ca6a8cf116437805fc8e519d"
LAYOUTS = ("four", "two", "one")
MARKER = "LOCALITY_CALL "


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()


def git(path, revision):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", revision], text=True
    ).strip()


def fixtures(source, folder):
    if sha(source.read_bytes()) != FIXTURE_SHA:
        raise ValueError("unexpected source Parquet fingerprint")
    data = pq.read_table(source)
    seen, selected = set(), []
    counts = Counter()
    for row in data.to_pylist():
        domain, key = row["domain"], row["text"].lower()
        if (
            domain in ("gsm8k", "paws-x-zh", "qqp")
            and counts[domain] < 48
            and key not in seen
        ):
            selected.append(row)
            counts[domain] += 1
            seen.add(key)
    if sorted(counts.values()) != [48] * 3:
        raise ValueError("fixture lacks 48 distinct source records per domain")

    # Interleave the four longest remaining records across shards in alternating
    # order. This keeps the grouped layout from putting all long documents together.
    selected.sort(key=lambda row: (-len(row["text"].encode()), row["id"]))
    bins = [[] for _ in range(4)]
    for i, row in enumerate(selected):
        slot = i % 4 if (i // 4) % 2 == 0 else 3 - i % 4
        bins[slot].append(row)
    originals = [row for bucket in bins for row in bucket]
    copies = []
    for i, original in enumerate(originals):
        for j in range(4):
            record = dict(original, __dj__uid=i * 4 + j)
            record["id"] += f"-rep{j}"
            record["attachment"] += f"-rep{j}"
            if j == 1:
                record["text"] = record["text"].lower()
            copies.append(record)

    expected = b"".join(
        line({k: v for k, v in row.items() if k != "__dj__uid"}) for row in copies[::4]
    )
    (folder / "expected.jsonl").write_bytes(expected)
    schema = data.schema.append(pa.field("__dj__uid", pa.int64()))
    metadata = {}
    for name, local_copies in zip(LAYOUTS, (4, 2, 1)):
        directory = folder / name
        directory.mkdir()
        shards = []
        all_rows = []
        for block in range(4):
            span = len(originals) // local_copies
            first = block // (4 // local_copies) * span
            copy_offset = block % (4 // local_copies) * local_copies
            part = [
                copies[idx * 4 + j]
                for idx in range(first, first + span)
                for j in range(copy_offset, copy_offset + local_copies)
            ]
            path = directory / f"part-{block}.parquet"
            pq.write_table(pa.Table.from_pylist(part, schema=schema), path)
            all_rows.extend(part)
            shards.append(
                {
                    "file": path.name,
                    "sha256": sha(path.read_bytes()),
                    "rows": len(part),
                    "utf8_text_bytes": sum(len(r["text"].encode()) for r in part),
                    "normalized_keys": len({r["text"].lower() for r in part}),
                    "uid_sha256": sha(line([r["__dj__uid"] for r in part])),
                }
            )
        if sorted(all_rows, key=lambda r: r["__dj__uid"]) != copies:
            raise ValueError("layouts have different full record multisets")
        oracle = {}
        for row in all_rows:
            oracle.setdefault(
                row["text"].lower(), {k: v for k, v in row.items() if k != "__dj__uid"}
            )
        if b"".join(map(line, oracle.values())) != expected:
            raise ValueError("layouts have different ordered representatives")
        metadata[name] = shards
    return metadata, {
        "rows": len(copies),
        "representatives": len(originals),
        "export_bytes": len(expected),
        "export_sha256": sha(expected),
        "ordered_by_uid_sha256": sha(b"".join(map(line, copies))),
        "sources": dict(counts),
    }


def worker(args):
    import ray
    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        RayBTSMinhashDeduplicatorWithUid,
    )

    count_calls = args.diagnostic

    class ObservedMinhash(RayBTSMinhashDeduplicatorWithUid):
        def calc_minhash(self, texts, uids):
            calls = 0
            if count_calls:
                original = self.tokenization_func

                def counted(text):
                    nonlocal calls
                    calls += 1
                    return original(text)

                self.tokenization_func = counted
            start = time.perf_counter()
            try:
                result = super().calc_minhash(texts, uids)
            finally:
                if count_calls:
                    self.tokenization_func = original
            print(
                MARKER
                + json.dumps(
                    {
                        "uids": list(uids),
                        "tokenizer_calls": calls if count_calls else None,
                        "seconds": time.perf_counter() - start,
                        "worker": os.getpid(),
                    }
                ),
                flush=True,
            )
            return result

    cluster_start = time.perf_counter()
    ray.init(
        address="local",
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=128 << 20,
        logging_level="ERROR",
    )
    ready = time.perf_counter()
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        op = ObservedMinhash(
            tokenization="character",
            window_size=10,
            num_permutations=128,
            jaccard_threshold=0.7,
            union_find_parallel_num=2,
            minhash_batch_size=256,
            work_dir=str(args.output),
        )
        # Each reader has one file. A directory read can coalesce small shards.
        reads = [
            ray.data.read_parquet(path.as_posix(), override_num_blocks=1)
            for path in sorted(args.input.glob("part-*.parquet"))
        ]
        ds = reads[0].union(*reads[1:])

        computed = op.run(ds)
        dispatched = time.perf_counter()
        rows = computed.take_all()
        filtered = time.perf_counter()
        with (args.output / "retained.jsonl").open("wb") as out:
            for row in rows:
                out.write(line(row))
        exported = time.perf_counter()
    finally:
        ray.shutdown()
    print(
        "LOCALITY_SESSION "
        + json.dumps(
            {
                "startup": ready - cluster_start,
                "setup_and_operator": dispatched - ready,
                "consume": filtered - dispatched,
                "export": exported - filtered,
                "shutdown": time.perf_counter() - exported,
                "requested_read_blocks": 4,
            }
        ),
        flush=True,
    )


def measure(args, source, dest, checkout, diagnostic, shards, expected):
    dest.mkdir()
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(checkout), *map(str, args.extra_pythonpath)]),
        PYTHONUTF8="1",
        RAY_DEDUP_LOGS="0",
        RAY_TMPDIR=str(dest),
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--input",
        str(source),
        "--output",
        str(dest),
    ]
    if diagnostic:
        command.append("--diagnostic")
    with (dest / "driver.log").open("wb") as log:
        start = time.perf_counter()
        child = subprocess.Popen(
            command, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        process = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            total = 0
            try:
                members = [process, *process.children(recursive=True)]
            except psutil.Error:
                members = []
            for member in members:
                try:
                    total += member.memory_info().rss
                except psutil.Error:
                    continue
            peak = max(peak, total)
            time.sleep(0.05)
        elapsed = time.perf_counter() - start
    if child.returncode:
        raise RuntimeError(f"Ray failed; see {dest / 'driver.log'}")
    if (dest / "retained.jsonl").read_bytes() != expected:
        raise RuntimeError(f"ordered representatives differ at {dest}")
    log = (
        (dest / "driver.log").read_text(encoding="utf-8", errors="replace").splitlines()
    )
    phases = next(
        json.loads(s.split("LOCALITY_SESSION ")[1])
        for s in log
        if s.startswith("LOCALITY_SESSION ")
    )
    minhash_seconds = next(
        float(s.split("MinHash time = ")[1]) for s in log if "MinHash time = " in s
    )
    calls = []
    for path in dest.glob("ray/session_[0-9]*/logs/worker-*.out"):
        for s in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if s.startswith(MARKER):
                calls.append(json.loads(s[len(MARKER) :]))
    calls.sort(key=lambda c: c["uids"][0])
    visited = [uid for trace in calls for uid in trace["uids"]]
    if sorted(visited) != list(range(576)):
        raise RuntimeError(
            f"worker traces do not cover every UID exactly once at {dest}"
        )
    shard_lookup = {s["uid_sha256"]: s["file"] for s in shards}
    workers = {pid: i for i, pid in enumerate(sorted({t["worker"] for t in calls}))}
    batches = []
    for trace in calls:
        uids = trace["uids"]
        digest = sha(line(uids))
        batches.append(
            {
                "worker": workers[trace["worker"]],
                "rows": len(uids),
                "uid_sha256": digest,
                "matching_shard": shard_lookup.get(digest),
                "unique_keys": len({uid // 4 for uid in uids}),
                "tokenizer_calls": trace["tokenizer_calls"],
                "wall_seconds": trace["seconds"],
            }
        )
    if sorted(b["matching_shard"] or "" for b in batches) != sorted(
        shard_lookup.values()
    ):
        raise RuntimeError(
            f"MinHash calls do not match the four ordered Parquet shards at {dest}"
        )
    return {
        "seconds": elapsed,
        "rows_per_second": len(visited) / elapsed,
        "minhash_seconds": minhash_seconds,
        "sampled_peak_rss_mib": peak / 2**20,
        "phases": phases,
        "batches": batches,
        "export_sha256": sha(expected),
    }


def run(args):
    root = args.output.resolve()
    root.mkdir()
    inputs = root / "inputs"
    inputs.mkdir()
    shards, summary = fixtures(args.fixture, inputs)
    expected = (inputs / "expected.jsonl").read_bytes()
    arms = {"main": args.main.resolve(), "reuse": args.reuse.resolve()}
    report = {
        "source_fixture_sha256": FIXTURE_SHA,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("ray", "pyarrow", "numpy", "psutil")
        },
        "python": sys.version.split()[0],
        "revisions": {k: git(v, "HEAD") for k, v in arms.items()},
        "trees": {k: git(v, "HEAD^{tree}") for k, v in arms.items()},
        "inputs": summary,
        "shards": shards,
        "runs": [],
        "diagnostics": [],
    }
    for round_index in range(args.rounds + 1):
        diagnostic = round_index == args.rounds
        layouts = LAYOUTS if round_index % 2 == 0 else tuple(reversed(LAYOUTS))
        arm_names = tuple(arms) if round_index % 2 == 0 else tuple(reversed(arms))
        for layout in layouts:
            for key in arm_names:
                session = (
                    "diag" if diagnostic else "r" + str(round_index + 1)
                ) + f"-{layout}-{key}"
                print("Starting", session, flush=True)
                value = measure(
                    args,
                    inputs / layout,
                    root / session,
                    arms[key],
                    diagnostic,
                    shards[layout],
                    expected,
                )
                ledger = report["diagnostics"] if diagnostic else report["runs"]
                item = {
                    "layout": layout,
                    "arm": key,
                    "round": None if diagnostic else round_index + 1,
                    **value,
                }
                if diagnostic:
                    for batch in value["batches"]:
                        if key == "main" and batch["tokenizer_calls"] != batch["rows"]:
                            raise ValueError("baseline failed to tokenize every row")
                        if (
                            key == "reuse"
                            and not batch["unique_keys"]
                            <= batch["tokenizer_calls"]
                            <= batch["rows"]
                        ):
                            raise ValueError("unexpected candidate lookup count")
                ledger.append(item)
                (root / "results.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"Verified {session} in {value['seconds']:.3f}s ({len(value['batches'])} MinHash calls)",
                    flush=True,
                )
    for layout in LAYOUTS:
        for arm in arms:
            cells = [
                r["rows_per_second"]
                for r in report["runs"]
                if (r["arm"], r["layout"]) == (arm, layout)
            ]
            print(layout, arm, f"{median(cells):.2f} median rows/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cli = sub.add_parser("run")
    for name in ("main", "reuse", "fixture", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    cli.add_argument("--rounds", type=int, default=2)
    cli = sub.add_parser("worker")
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--diagnostic", action="store_true")
    options = parser.parse_args()
    if options.action == "worker":
        worker(options)
    elif options.rounds < 2 or options.rounds % 2:
        parser.error("--rounds must be positive and even")
    else:
        run(options)
