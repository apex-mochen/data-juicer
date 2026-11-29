"""Compare two Data-Juicer checkouts on the same mixed-language corpus."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

OP = "benchmark_contamination_filter"
THRESHOLD = 0.3
SEED = 431


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def cli_dependencies(checkout, overlay, packages=("datasets", "numpy", "psutil", "pyarrow")):
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout])}
    command = (
        "import json, sys; from importlib.metadata import version; "
        "print(json.dumps({name: version(name) for name in sys.argv[1:]}))"
    )
    return json.loads(
        subprocess.check_output([sys.executable, "-c", command, *packages], cwd=checkout, env=environment, text=True)
    )


def stage_times(log_path):
    markers = (
        "Preparing process operators...",
        "Processing data with DAG monitoring...",
        "Exporting dataset to disk...",
    )
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    before_index, before_process, before_export = (
        next(datetime.fromisoformat(line[:23]) for line in lines if marker in line) for marker in markers
    )
    return {
        "operator_preparation_seconds": (before_process - before_index).total_seconds(),
        "dataset_processing_seconds": (before_export - before_process).total_seconds(),
    }


def measure_cli(command, checkout, environment, log_path):
    peak = missed = 0
    with log_path.open("wb") as log:
        start = perf_counter()
        child = subprocess.Popen(command, cwd=checkout, env=environment, stdout=log, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                rss = 0
                for member in [process, *process.children(recursive=True)]:
                    try:
                        rss += member.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak = max(peak, rss)
            except (psutil.Error, OSError):
                missed += 1
            sleep(0.05)
        seconds = perf_counter() - start
    if child.returncode:
        raise RuntimeError(f"{log_path.parent.name} exited {child.returncode}. See {log_path}.")
    return {"seconds": seconds, "peak_process_tree_rss_mib": peak / 2**20, "missed_rss_samples": missed}


def prepare(corpus, directory, input_rows, injected_rows):
    rows = pq.read_table(corpus, columns=["id", "domain", "text"]).to_pylist()
    random.Random(SEED).shuffle(rows)
    query, reference = rows[:input_rows], rows[input_rows:]
    if len(reference) < injected_rows:
        raise ValueError("The source contains too few rows for this split")
    injected = set()
    for sample, source in zip(query[:injected_rows], reference[:injected_rows]):
        sample.update(text=source["text"], domain=source["domain"])
        injected.add(sample["id"])
    query_path = directory / "input.parquet"
    reference_path = directory / "reference.jsonl"
    pq.write_table(pa.Table.from_pylist(query), query_path)
    with reference_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in reference:
            stream.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")
    identities = {
        "corpus_sha256": sha256(corpus),
        "query_sha256": sha256(query_path),
        "reference_sha256": sha256(reference_path),
        "query_domains": dict(Counter(row["domain"] for row in query)),
        "reference_domains": dict(Counter(row["domain"] for row in reference)),
    }
    return query_path, reference_path, injected, identities


def run(
    checkout,
    recipe_root,
    tag,
    source,
    reference,
    cache,
    overlay,
    workers,
    *,
    threshold=THRESHOLD,
    trace_num=None,
    trace_order=None,
    scored_parquet=False,
    scoring_options=None,
    hash_outputs=True,
):
    job = recipe_root / tag
    job.mkdir()
    output = job / ("retained.parquet" if scored_parquet else "retained.jsonl")
    stats = job / "retained_stats.jsonl"
    scored_path = job / "scored.parquet"
    log_path = job / "cli.log"
    recipe = job / "recipe.yaml"
    sources = [source] if isinstance(source, Path) else source
    recipe.write_text(
        json.dumps(
            {
                "project_name": "contamination-multilingual",
                "dataset": {"configs": [{"type": "local", "path": path.as_posix()} for path in sources]},
                "load_dataset_kwargs": {"num_proc": 1},
                "export_path": output.as_posix(),
                "work_dir": job.as_posix(),
                "job_id": tag,
                "np": workers,
                "auto_op_parallelism": False,
                "use_cache": False,
                "cache_compress": None,
                **(
                    {"open_tracer": True, "trace_num": trace_num, "op_list_to_trace": [OP]}
                    if trace_num is not None
                    else {}
                ),
                "process": [
                    {
                        OP: {
                            "benchmark_path": reference.as_posix(),
                            "ngram_size": 13,
                            "threshold": threshold,
                            **({"index_cache_dir": cache.as_posix()} if cache is not None else {}),
                            **({"trace_order": trace_order} if trace_order is not None else {}),
                            **({"stats_export_path": scored_path.as_posix()} if scored_parquet else {}),
                            **(scoring_options or {}),
                        }
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary = job / "temporary"
    temporary.mkdir()
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(path) for path in [*overlay, checkout]),
        "HF_DATASETS_CACHE": str(recipe_root / "reader-cache"),
        "TMPDIR": str(temporary),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    command = [sys.executable, "tools/process_data.py", "--config", str(recipe)]
    metrics = measure_cli(command, checkout, environment, log_path)
    metrics["tag"] = tag
    if hash_outputs:
        metrics.update(export_sha256=sha256(output), stats_sha256=sha256(stats))
    metrics.update(stage_times(log_path))
    if scored_parquet:
        kept = pq.read_table(output, columns=["id"])["id"].to_pylist()
        if hash_outputs:
            metrics["scored_sha256"] = sha256(scored_path)
        metrics["scored_rows"] = pq.read_metadata(scored_path).num_rows
    else:
        kept = [row["id"] for row in read_jsonl(output)]
    print(
        f"{tag}: {metrics['seconds']:.3f}s ({metrics['peak_process_tree_rss_mib']:.1f} MiB), {len(kept)} retained",
        flush=True,
    )
    return metrics, kept


def benchmark(args):
    root = args.output.resolve()
    root.mkdir(parents=True)
    source, reference, injected, identities = prepare(args.corpus, root, args.query_rows, args.positive_rows)
    checkouts = {"before": args.before.resolve(), "after": args.after.resolve()}
    overlay = [path.resolve() for path in args.pythonpath]
    warm_cache = root / "shared-index"
    common = (source, reference)

    def execute(variant, tag, cache, *, threshold=THRESHOLD):
        return run(checkouts[variant], root, tag, *common, cache, overlay, args.workers, threshold=threshold)

    prime, expected_kept = execute("before", "prime", warm_cache)
    (index_path,) = warm_cache.glob("*.bin")
    index_sha = sha256(index_path)
    index_mtime = index_path.stat().st_mtime_ns
    assert injected.isdisjoint(expected_kept)
    cases = {mode: {variant: [] for variant in checkouts} for mode in ("cold_index", "warm_index")}
    for repeat in range(args.repeats):
        for mode in cases:
            for variant in tuple(checkouts) if repeat % 2 == 0 else tuple(reversed(checkouts)):
                tag = f"{mode}-{repeat}-{variant}"
                cache = warm_cache if mode == "warm_index" else root / f"{tag}-index"
                metrics, kept = execute(variant, tag, cache)
                assert kept == expected_kept, tag
                for key in ("export_sha256", "stats_sha256"):
                    assert metrics[key] == prime[key], (tag, key)
                (case_index,) = cache.glob("*.bin")
                assert sha256(case_index) == index_sha, tag
                if mode == "warm_index":
                    assert case_index.stat().st_mtime_ns == index_mtime, tag
                cases[mode][variant].append(metrics)

    audit_before, before_ids = execute("before", "audit-before", warm_cache, threshold=1.0)
    audit_after, after_ids = execute("after", "audit-after", warm_cache, threshold=1.0)
    assert before_ids == after_ids == pq.read_table(source, columns=["id"])["id"].to_pylist()
    for key in ("export_sha256", "stats_sha256"):
        assert audit_before[key] == audit_after[key], key
    summary = {}
    for mode, variants in cases.items():
        summary[mode] = {}
        for variant, samples in variants.items():
            seconds = median(row["seconds"] for row in samples)
            summary[mode][variant] = {
                "median_seconds": seconds,
                "rows_per_second": args.query_rows / seconds,
                "peak_rss_mib": max(row["peak_process_tree_rss_mib"] for row in samples),
            }
    revisions = {
        variant: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        for variant, checkout in checkouts.items()
    }
    results = {
        **identities,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "workers": args.workers,
        "revisions": revisions,
        "dependencies": cli_dependencies(checkouts["after"], overlay),
        "query_rows": args.query_rows,
        "reference_rows": sum(identities["reference_domains"].values()),
        "threshold": THRESHOLD,
        "index_bytes": index_path.stat().st_size,
        "index_sha256": index_sha,
        "retained_rows": len(expected_kept),
        "injected_positives_detected": len(injected),
        "retained_sha256": prime["export_sha256"],
        "all_stats_sha256": audit_before["stats_sha256"],
        "sessions": cases,
        "summary": summary,
    }
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("before", "after", "corpus", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--query-rows", type=int, default=35_189)
    parser.add_argument("--positive-rows", type=int, default=319)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    benchmark(parser.parse_args())
