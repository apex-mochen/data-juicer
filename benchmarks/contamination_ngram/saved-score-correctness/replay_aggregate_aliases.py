"""Replay named-suite aggregate key reuse across two Data-Juicer checkouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_fixture(args):
    import pyarrow.parquet as pq

    args.fixture.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(args.query)
    assert (table.num_rows, digest(args.query), digest(args.reference)) == (
        35189,
        "53793848691fbfb288b7bbe09447b8e5506582b0fd3a154bbdb9e0ef6dded9c3",
        "a49e2a021856994c712d2bd577401548289bd3946f55f28edc89355b7b26e1f5",
    )
    for i in range(4):
        start, stop = i * len(table) // 4, (i + 1) * len(table) // 4
        pq.write_table(table.slice(start, stop-start), args.fixture / f"input-{i:02}.parquet")
    with ExitStack() as stack, args.reference.open("rb") as source:
        targets = [stack.enter_context((args.fixture / f"reference-{i}.jsonl").open("wb")) for i in range(4)]
        for i, line in enumerate(source):
            targets[i % 4].write(line)


def run_stage(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from data_juicer.core.data import NestedDataset
    from data_juicer.core.exporter import Exporter
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter as Score
    if args.cpu_no_model_cleanup:
        from data_juicer.ops import base_op
        from data_juicer.utils.model_utils import MODEL_ZOO

        def assert_no_models_to_release():
            assert not MODEL_ZOO, "this CPU replay must never load a model"

        base_op.free_models = assert_no_models_to_release

    data = args.fixture
    paths = sorted(data.glob("input-*.parquet"))
    assert len(paths) == 4
    options = dict(ngram_size=13, threshold=0.3, auto_op_parallelism=False, num_proc=1)
    suites = {f"suite_{i}": str(data / f"reference-{i}.jsonl") for i in range(4)}
    if args.stage in ("prepare", "typed"):
        dataset = NestedDataset(pa.concat_tables([pq.read_table(path) for path in paths]))
    elif args.stage == "oracle":
        # This input has the same on-disk stats representation as the cached arm
        # and no suite breakdown. The suite scorer must calculate every row.
        dataset = NestedDataset(pq.read_table(args.out / "single-reference.parquet"))
    else:
        dataset = NestedDataset(pq.read_table(args.out / "prior.parquet"))
    if args.stage == "prepare":
        prior = Score(benchmark_path=suites["suite_0"], **options).run(dataset, reduce=False)
        prior.to_parquet(str(args.out / "single-reference.parquet"))
        named = Score(benchmark_suites=suites, contamination_ratio_key="suite_ratio",
                      contamination_ngram_count_key="suite_hits", **options)
        prior = named.run(prior, reduce=False)
        prior.to_parquet(str(args.out / "prior.parquet"))
        return
    arm = args.out / args.stage
    arm.mkdir(exist_ok=True)
    exporter = Exporter(str(arm / "retained.parquet"), export_stats=False, keep_stats_in_res_ds=True)
    score = Score(benchmark_suites=suites, stats_export_path=str(arm / "scores.parquet"), **options)
    retained = score.run(dataset, exporter=exporter)
    exporter.export(retained)


def child(cmd, source, log, cache):
    env = dict(os.environ)
    cache.mkdir(parents=True, exist_ok=True)
    module_path = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    env.update(PYTHONPATH=module_path, PYTHONUTF8="1", TEMP=str(cache), TMP=str(cache),
               HF_HOME=str(cache / "hf"), DATA_JUICER_CACHE_HOME=str(cache / "dj"),
               HF_DATASETS_DISABLE_PROGRESS_BARS="1", PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    with log.open("wb") as stream:
        subprocess.run(cmd, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - start


def execute(args):
    args.out.mkdir(parents=True, exist_ok=True)
    timings = {}
    for stage, source in [("prepare", args.before), ("oracle", args.before), ("before", args.before), ("after", args.after), ("typed", args.before)]:
        raw = [sys.executable, str(Path(__file__).resolve()), "--stage", stage,
               "--fixture", str(args.fixture), "--out", str(args.out)]
        if args.cpu_no_model_cleanup:
            raw.append("--cpu-no-model-cleanup")
        times = {"read_score_filter_export_seconds": child(raw, source, args.out / f"{stage}.log", args.out / "cache" / stage)}
        if stage != "prepare":
            arm = args.out / stage
            command = [sys.executable, str(args.queue / "tools/postprocess/contamination_review.py"),
                       "--shards", str(arm / "scores.parquet"), "--output", str(arm / "review.parquet"),
                       "--budget", "319", "--threshold", "0.3"]
            times["review_seconds"] = child(command, args.queue, arm / "queue.log", args.out / "cache" / stage)
        timings[stage] = times
        (args.out / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
        print(stage, times, flush=True)


def verify(args):
    import importlib.metadata as md
    import platform
    import pyarrow.parquet as pq
    from datasets.utils.json import ujson_loads

    def col(arm, name):
        return pq.read_table(args.out / arm / name, columns=["id"])["id"].to_pylist()

    def read_stats(path):
        data = pq.read_table(path, columns=["id", "__dj__stats__"]).to_pylist()
        for row in data:
            stats = row["__dj__stats__"]
            if isinstance(stats, str):
                row["__dj__stats__"] = json.loads(stats)
        return data

    def scores(arm):
        return read_stats(args.out / arm / "scores.parquet")

    def ordered_id_hash(ids):
        return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

    refs = [args.fixture / f"reference-{i}.jsonl" for i in range(4)]
    oracle = scores("oracle")
    kept = col("oracle", "retained.parquet")
    queue = col("oracle", "review.parquet")
    assert len(oracle) == 35189 and len(queue) == 319
    assert len({row["id"] for row in oracle}) == len(oracle)
    single_stats = read_stats(args.out / "single-reference.parquet")
    assert all("contamination_breakdown" not in row["__dj__stats__"] for row in single_stats)
    del single_stats
    prior = read_stats(args.out / "prior.parquet")
    for gold, prepared in zip(oracle, prior, strict=True):
        assert gold["id"] == prepared["id"]
        a, b = gold["__dj__stats__"], prepared["__dj__stats__"]
        assert a["contamination_breakdown"] == b["contamination_breakdown"]
        assert (a["contamination_ratio"], a["contamination_ngram_count"]) == (b["suite_ratio"], b["suite_hits"])
    retained_set, queue_set = set(kept), set(queue)
    summary = {}
    for arm in ("oracle", "before", "after"):
        rows, retained, reviewed = scores(arm), col(arm, "retained.parquet"), col(arm, "review.parquet")
        bad_ratio = bad_count = bad_suites = 0
        for gold, rec in zip(oracle, rows, strict=True):
            assert gold["id"] == rec["id"]
            gold_stats, actual = gold["__dj__stats__"], rec["__dj__stats__"]
            bad_ratio += gold_stats["contamination_ratio"] != actual["contamination_ratio"]
            bad_count += gold_stats["contamination_ngram_count"] != actual["contamination_ngram_count"]
            bad_suites += gold_stats["contamination_breakdown"] != actual["contamination_breakdown"]
        summary[arm] = dict(aggregate_ratio_mismatches=bad_ratio, aggregate_count_mismatches=bad_count,
                            suite_or_fingerprint_mismatches=bad_suites, retained_rows=len(retained),
                            wrongly_retained=len(set(retained) - retained_set), wrongly_dropped=len(retained_set - set(retained)),
                            retained_ids_order_equal=retained == kept, ordered_retained_sha256=ordered_id_hash(retained),
                            review_rows=len(reviewed), review_set_overlap=len(set(reviewed) & queue_set),
                            review_positions_equal=sum(x == y for x, y in zip(reviewed, queue, strict=True)),
                            review_ids_order_equal=reviewed == queue, ordered_review_sha256=ordered_id_hash(reviewed))
    revisions = {arm: subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
                 for arm,repo in [("before",args.before), ("after",args.after), ("queue",args.queue)]}
    typed_dir = args.typed_reference or args.out / "typed"
    typed_rows = read_stats(typed_dir / "scores.parquet")
    typed_kept = pq.read_table(typed_dir / "retained.parquet", columns=["id"])["id"].to_pylist()
    typed_reviewed = pq.read_table(typed_dir / "review.parquet", columns=["id"])["id"].to_pylist()
    typed_only = set(typed_kept) - retained_set
    assert len(typed_rows) == len(oracle)
    candidate_rows = pq.read_table(args.out / "after" / "scores.parquet", columns=["id", "__dj__stats__"]).to_pylist()
    boundary = []
    ratio_differences = count_differences = suite_mismatches = 0
    for gold, row in zip(typed_rows, candidate_rows, strict=True):
        assert gold["id"] == row["id"]
        typed_stats = gold["__dj__stats__"]
        persisted = json.loads(row["__dj__stats__"])
        ratio_differences += typed_stats["contamination_ratio"] != persisted["contamination_ratio"]
        count_differences += typed_stats["contamination_ngram_count"] != persisted["contamination_ngram_count"]
        suite_mismatches += typed_stats["contamination_breakdown"] != persisted["contamination_breakdown"]
        if row["id"] in typed_only:
            boundary.append((typed_stats["contamination_ratio"], persisted["contamination_ratio"],
                             ujson_loads(row["__dj__stats__"])["contamination_ratio"]))
    assert len(boundary) == len(typed_only)
    cross = dict(typed_retained_rows=len(typed_kept), json_retained_rows=len(kept),
                 typed_only_count=len(typed_only), json_only_count=len(retained_set - set(typed_kept)),
                 typed_vs_json_persisted_ratio_mismatches=ratio_differences,
                 typed_vs_json_persisted_count_mismatches=count_differences,
                 typed_vs_json_suite_or_fingerprint_mismatches=suite_mismatches,
                 typed_equal_and_json_decoded_above_threshold=sum(a == b == 0.3 and c > 0.3 for a,b,c in boundary),
                 distinct_boundary_values=sorted(set(boundary)), review_positions_equal=sum(
                     a == b for a,b in zip(typed_reviewed, queue, strict=True)))
    result = dict(revisions=revisions, input_rows=len(oracle), cpu_no_model_cleanup=args.cpu_no_model_cleanup,
                  environment=dict(python=platform.python_version(), platform=platform.platform(), packages={
                      name:md.version(name) for name in ("datasets", "pandas", "pyarrow", "numpy")}),
                  input_sha256={p.name: digest(p) for p in sorted(args.fixture.glob("input-*.parquet"))},
                  reference_sha256={p.name: digest(p) for p in refs}, all_prepared_and_oracle_suites_and_signatures_equal=True,
                  timings=json.loads((args.out/"timings.json").read_text()), results=summary, typed_vs_json=cross)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    assert summary["before"]["wrongly_retained"] > 0 and summary["before"]["review_positions_equal"] < 319
    assert summary["after"] == summary["oracle"], summary
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "out", "before", "after", "queue", "query", "reference", "typed-reference"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=key in ("fixture", "out"))
    parser.add_argument("--stage", choices=["prepare","oracle","before","after","typed"])
    parser.add_argument("--verify-only", action="store_true", help="Verify previously completed arm outputs")
    parser.add_argument("--cpu-no-model-cleanup", action="store_true",
                        help="On a CPU-only scoring installation, assert the model registry is empty in place of CUDA cache cleanup.")
    args = parser.parse_args()
    if bool(args.query) != bool(args.reference):
        parser.error("--query and --reference must be supplied together")
    if args.query:
        prepare_fixture(args)
    if args.stage:
        run_stage(args)
    else:
        if not args.verify_only:
            execute(args)
        verify(args)
