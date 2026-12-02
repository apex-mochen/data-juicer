"""Replay complete Data-Juicer scoring jobs before and after a builder process exits."""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import monotonic, sleep
from unittest.mock import patch

OP = "benchmark_contamination_filter"
STATS = "__dj__stats__"
QUERY_SHA = "5141806c9c9a425ca09652d1ff99a8ef95229bb14bf6c73fea6b36d542a1106b"
REF_SHA = "a49e2a021856994c712d2bd577401548289bd3946f55f28edc89355b7b26e1f5"
GOLDEN = [
    "4f1f7e621612c950978d86a47d9f448fa17533c10b196a080e1ae367386a9b0a",
    "4868c1a25250413d594b65305800179b78adf49e524b04fc8236c6bdacfe1627",
    "9fb363359c39e727bdda5a7ac0cee1ce81bda630524ccb25ef8830c2df676249",
]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worker(config, fault):
    from data_juicer.ops import base_op
    from data_juicer.ops.filter import benchmark_contamination_filter as mod
    from data_juicer.utils.lazy_loader import LazyLoader

    typ = mod.BenchmarkContaminationFilter
    job = config.parent
    real_build, real_write = typ._index_texts, typ._write_cached_index

    def count_build(self, *args):
        with (job / "builds").open("a") as out:
            out.write("build\n")
        return real_build(self, *args)

    def wait_for_parent():
        (job / "staging-ready").touch()
        sleep(120)
        raise RuntimeError("parent did not interrupt the isolated staging process")

    def hold_write(path, index):
        if fault == "complete":
            real_replace = os.replace

            def hold_replace(src, dst):
                if Path(dst) == path:
                    wait_for_parent()
                return real_replace(src, dst)

            with patch.object(os, "replace", hold_replace):
                real_write(path, index)
        else:
            # Pause inside the real staging stream after flushing half the payload.
            # The old implementation opens via tempfile, the new via os.fdopen.
            target, factory = (
                (mod.tempfile, "NamedTemporaryFile")
                if hasattr(mod, "tempfile") and "NamedTemporaryFile" in real_write.__code__.co_names
                else (os, "fdopen")
            )
            real_factory = getattr(target, factory)

            class Writer:
                def __init__(self, *args, **kwargs):
                    self.inner = real_factory(*args, **kwargs)

                def __enter__(self):
                    self.stream = self.inner.__enter__()
                    return self

                @property
                def name(self):
                    return self.stream.name

                def __exit__(self, *exc):
                    return self.inner.__exit__(*exc)

                def write(self, data):
                    view = memoryview(data).cast("B")
                    if len(view) > 32:
                        self.stream.write(view[: len(view) // 2])
                        self.stream.flush()
                        wait_for_parent()
                    return self.stream.write(data)

            with patch.object(target, factory, Writer):
                real_write(path, index)

    acquire = mod.FileLock.acquire

    def report_lease(lock, *args, **kwargs):
        (job / "acquire").touch()
        return acquire(lock, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(typ, "_index_texts", count_build))
        if fault in {"complete", "partial"}:
            stack.enter_context(patch.object(typ, "_write_cached_index", staticmethod(hold_write)))
        if fault == "timeout":
            stack.enter_context(patch.object(mod, "INDEX_CACHE_LOCK_TIMEOUT", 0))
        if fault != "normal":
            stack.enter_context(patch.object(mod.FileLock, "acquire", report_lease))
        stack.enter_context(patch.object(base_op, "free_models", lambda: None))
        stack.enter_context(
            patch.object(LazyLoader, "_install_package", side_effect=RuntimeError("offline replay"))
        )
        sys.argv = ["tools/process_data.py", "--config", str(config)]
        runpy.run_path("tools/process_data.py", run_name="__main__")


def start(checkout, root, name, cache, source, reference, fault):
    job = root / name
    job.mkdir()
    recipe = {
        "project_name": "contamination-multilingual",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "load_dataset_kwargs": {"num_proc": 1},
        "export_path": (job / "retained.parquet").as_posix(),
        "work_dir": job.as_posix(),
        "job_id": name,
        "np": 2,
        "auto_op_parallelism": False,
        "use_cache": False,
        "cache_compress": None,
        "open_tracer": True,
        "trace_num": 319,
        "op_list_to_trace": [OP],
        "process": [
            {
                OP: {
                    "benchmark_path": reference.as_posix(),
                    "ngram_size": 13,
                    "threshold": 0.3,
                    "index_cache_dir": cache.as_posix(),
                    "trace_order": "highest_overlap",
                    "stats_export_path": (job / "scored.parquet").as_posix(),
                }
            }
        ],
    }
    config = job / "recipe.yaml"
    config.write_text(json.dumps(recipe))
    (job / "temp").mkdir()
    env = dict(
        os.environ,
        HF_DATASETS_CACHE=str(root / "reader-cache"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TMP=str(job / "temp"),
        TEMP=str(job / "temp"),
        TMPDIR=str(job / "temp"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join([str(checkout), os.environ.get("PYTHONPATH", "")]),
    )
    now = monotonic()
    with (job / "cli.log").open("w", encoding="utf-8") as log:
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "worker", str(config), fault],
            cwd=checkout,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return p, now, job


def wait_marker(handle, name):
    p, begin, job = handle
    while not (job / name).exists():
        if p.poll() is not None or monotonic() - begin > 105:
            raise RuntimeError(f"{job.name} did not reach {name}: exit={p.poll()}")
        sleep(0.02)


def verify(handle, corpus, golden):
    import pyarrow.parquet as pq

    p, start_time, job = handle
    status = p.wait(timeout=180)
    elapsed = monotonic() - start_time
    if status:
        raise RuntimeError(f"{job.name} failed: {status}. See cli.log")
    scored, retained, trace = (
        job / "scored.parquet",
        job / "retained.parquet",
        job / "trace" / f"sample_trace-{OP}.jsonl",
    )
    outputs = [digest(x) for x in (scored, retained, trace)]
    assert outputs == golden, (job.name, outputs, golden)
    rows = pq.read_table(scored, columns=["id", STATS]).to_pylist()
    keep = [row["id"] for row in rows if row[STATS]["contamination_ratio"] <= 0.3]
    reject = [row for row in rows if row[STATS]["contamination_ratio"] > 0.3]
    reject.sort(key=lambda r: (-r[STATS]["contamination_ratio"], -r[STATS]["contamination_ngram_count"]))
    queue = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == corpus
    assert pq.read_table(retained, columns=["id"])["id"].to_pylist() == keep
    assert [{key: row[key] for key in ("id", STATS)} for row in queue] == reject[:319]
    return {
        "session": job.name,
        "seconds": elapsed,
        "scored": len(rows),
        "retained": len(keep),
        "queue": len(queue),
        "builds": len((job / "builds").read_text().splitlines()) if (job / "builds").exists() else 0,
        "output_sha256": outputs,
    }


def stages(cache):
    return {
        p.name: p.stat().st_size
        for p in sorted(cache.iterdir())
        if p.suffix in {".tmp", ".pending"} and p.name != "foreign.pending"
    }


def run(args):
    import pyarrow.parquet as pq

    jobs = dict(baseline=args.baseline.resolve(), candidate=args.candidate.resolve())
    source = args.fixture.resolve() / "input.parquet"
    reference = args.fixture.resolve() / "reference.jsonl"
    assert digest(source) == QUERY_SHA and digest(reference) == REF_SHA
    gold = args.golden
    golden = (
        GOLDEN
        if gold == Path("-")
        else [
            digest(x)
            for x in (
                gold / "scored.parquet",
                gold / "retained.parquet",
                gold / "trace" / f"sample_trace-{OP}.jsonl",
            )
        ]
    )
    assert golden == GOLDEN
    corpus = pq.read_table(source, columns=["id"])["id"].to_pylist()
    assert len(corpus) == 35189
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    results = {
        "reference_sha256": REF_SHA,
        "query_sha256": QUERY_SHA,
        "rows": len(corpus),
        "reference_rows": 61843,
        "golden_output_sha256": golden,
        "faults": [],
        "controls": [],
    }

    def save():
        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    def cache_at(name):
        cache = root / name
        cache.mkdir()
        (cache / "foreign.pending").write_bytes(b"unrelated cache entry")
        return cache

    if args.timeout_probe:
        cache = cache_at("busy-cache")
        owner = start(jobs["candidate"], root, "busy-owner", cache, source, reference, "complete")
        try:
            wait_marker(owner, "staging-ready")
            (staged,) = cache.glob("benchmark-ngram-*.pending")
            prior = (digest(staged), staged.stat().st_mtime_ns)
            fallback = verify(
                start(jobs["candidate"], root, "timeout-fallback", cache, source, reference, "timeout"),
                corpus,
                golden,
            )
            assert fallback["builds"] == 1 and not list(cache.glob("*.bin"))
            assert (digest(staged), staged.stat().st_mtime_ns) == prior and owner[0].poll() is None
        finally:
            if owner[0].poll() is None:
                owner[0].kill()
            owner[0].wait(timeout=15)
        retry = verify(
            start(jobs["candidate"], root, "timeout-retry", cache, source, reference, "normal"),
            corpus,
            golden,
        )
        assert retry["builds"] == 0 and not stages(cache)
        assert (cache / "foreign.pending").read_bytes() == b"unrelated cache entry"
        results["timeout_probe"] = {"fallback": fallback, "retry": retry, "unchanged_staged_sha256": prior[0]}
        save()
        return
    interruptions = (
        () if args.controls_only else (("complete", list(jobs)), ("partial", list(reversed(jobs))))
    )
    for fault, order in interruptions:
        for variant in order:
            if args.candidate_only and variant != "candidate":
                continue
            checkout = jobs[variant]
            prefix = f"{fault}-{variant}"
            cache = cache_at(prefix + "-cache")
            owner = start(checkout, root, prefix + "-owner", cache, source, reference, fault)
            try:
                wait_marker(owner, "staging-ready")
                before = stages(cache)
                assert len(before) == 1 and not list(cache.glob("*.bin"))
                follower = start(checkout, root, prefix + "-follower", cache, source, reference, "follower")
                wait_marker(follower, "acquire")
                assert follower[0].poll() is None and not (follower[2] / "builds").exists()
            finally:
                if owner[0].poll() is None:
                    owner[0].kill()
                owner[0].wait(timeout=15)
            record = verify(follower, corpus, golden)
            remaining = stages(cache)
            (entry,) = cache.glob("*.bin")
            assert record["builds"] == (0 if variant == "candidate" and fault == "complete" else 1)
            assert remaining == ({} if variant == "candidate" else before)
            assert (cache / "foreign.pending").read_bytes() == b"unrelated cache entry"
            results["faults"].append(
                {
                    **record,
                    "interrupted_staging_bytes": sum(before.values()),
                    "leftover_bytes": sum(remaining.values()),
                    "published_sha256": digest(entry),
                }
            )
            save()
            print(
                record["session"],
                record["builds"],
                sum(before.values()),
                sum(remaining.values()),
                round(record["seconds"], 3),
                flush=True,
            )
    for pair in range(args.start_pair, args.start_pair + args.pairs):
        for variant in list(jobs) if pair % 2 == 0 else list(reversed(jobs)):
            prefix = f"control-{pair}-{variant}"
            cache = cache_at(prefix + "-cache")
            for mode in ("cold", "warm"):
                record = verify(
                    start(jobs[variant], root, prefix + "-" + mode, cache, source, reference, "normal"),
                    corpus,
                    golden,
                )
                assert record["builds"] == int(mode == "cold") and not stages(cache)
                results["controls"].append(record)
                save()
                print(record["session"], round(record["seconds"], 3), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("baseline", "candidate", "fixture", "golden", "output"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--pairs", type=int, default=2)
        parser.add_argument("--start-pair", type=int, default=0)
        parser.add_argument("--controls-only", action="store_true")
        parser.add_argument(
            "--candidate-only", action="store_true", help="Repeat interruptions on the final candidate only"
        )
        parser.add_argument(
            "--timeout-probe",
            action="store_true",
            help="Test a non-owner while the publisher still holds the lock",
        )
        run(parser.parse_args())
