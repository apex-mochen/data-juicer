"""Replay strict and row-tolerant Data-Juicer score layouts through review."""

import argparse
import hashlib
import json
import os
import runpy
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"
BREAKDOWN = "contamination_breakdown"
SUITES = ("gsm8k", "paws-x-zh", "qqp")
BUDGET = 319
GSM8K_SEATS = 64
THRESHOLD = 0.3


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def launch(checkout, command, log):
    with log.open("wb") as sink:
        started = perf_counter()
        process = subprocess.run(
            command, cwd=checkout, stdout=sink, stderr=subprocess.STDOUT, timeout=180,
            env={**os.environ, "PYTHONPATH": str(checkout), "PYTHONUTF8": "1"},
        )
        return process.returncode, perf_counter() - started


def score_cli(config):
    from data_juicer.ops import base_op
    from data_juicer.utils.lazy_loader import LazyLoader

    def block_install(*args, **kwargs):
        raise RuntimeError("Install Data-Juicer's CPU scoring dependencies before running this replay")

    base_op.free_models = lambda: None
    LazyLoader._install_package = block_install
    sys.argv = ["tools/process_data.py", "--config", config]
    runpy.run_path("tools/process_data.py", run_name="__main__")


def score_one(checkout, root, source, refs, tolerant, workers):
    mode = "tolerant" if tolerant else "strict"
    job = root / mode / source.stem
    job.mkdir(parents=True)
    recipe = {
        "job_id": job.name,
        "project_name": "score-layout-replay",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "load_dataset_kwargs": {"num_proc": 1},
        "np": workers,
        "auto_op_parallelism": False,
        "use_cache": False,
        "open_tracer": False,
        "strict_preflight": True,
        "work_dir": job.as_posix(),
        "export_path": (job / "retained.parquet").as_posix(),
        "process": [
            {"benchmark_contamination_filter": {
                "benchmark_suites": {name: path.as_posix() for name, path in refs.items()},
                "skip_op_error": tolerant,
                "record_score_provenance": True,
                "ngram_size": 13,
                "threshold": THRESHOLD,
                "index_cache_dir": (root / "index-cache").as_posix(),
                "stats_export_path": (job / "scored.parquet").as_posix(),
                "stats_export_columns": ["id", "text"],
            }}
        ],
    }
    path = job / "recipe.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    log = job / "cli.log"
    rc, seconds = launch(checkout, [sys.executable, str(Path(__file__).resolve()), "--score-cli", str(path)], log)
    if rc:
        raise RuntimeError(f"Scoring {mode}/{source.name} failed. See {log}.")
    return {
        "shard": source.name,
        "mode": mode,
        "seconds": seconds,
        "scored_rows": pq.read_metadata(job / "scored.parquet").num_rows,
        "retained_rows": pq.read_metadata(job / "retained.parquet").num_rows,
    }


def get_archives(root):
    return {
        mode: sorted((root / mode).glob("input-*/scored.parquet"))
        for mode in ("strict", "tolerant")
    }


def compare_scores(archived):
    strict_type = pq.read_schema(archived["strict"][0]).field(STATS).type
    tolerant_type = pq.read_schema(archived["tolerant"][0]).field(STATS).type
    if strict_type.equals(tolerant_type):
        raise ValueError("This scorer build produced only one score layout")
    if not (pa.types.is_struct(strict_type) and pa.types.is_struct(tolerant_type)):
        raise ValueError("Both scores must be Arrow structs")
    retained = 0
    scores = []
    for strict, tolerant in zip(archived["strict"], archived["tolerant"], strict=True):
        left = pq.read_table(strict)
        right = pq.read_table(tolerant)
        if not left.schema.field(STATS).type.equals(strict_type):
            raise AssertionError(strict)
        if not right.schema.field(STATS).type.equals(tolerant_type):
            raise AssertionError(tolerant)
        if left.to_pylist() != right.to_pylist():
            raise AssertionError(f"Scorer output mismatch in {strict.parent.name}")
        left_kept = pq.read_table(strict.parent / "retained.parquet", columns=["id"])
        right_kept = pq.read_table(tolerant.parent / "retained.parquet", columns=["id"])
        if not left_kept.equals(right_kept):
            raise AssertionError(f"Retained row IDs differ in {strict.parent.name}")
        retained += left_kept.num_rows
        scores.extend(left.to_pylist())
    return scores, retained, [field.name for field in strict_type], [field.name for field in tolerant_type]


def prepare(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    corpus = args.fixture.resolve()
    inputs = sorted(corpus.glob("input-*.parquet"))
    if len(inputs) != 4 or sum(pq.read_metadata(path).num_rows for path in inputs) != 35189:
        raise ValueError("Expected four input shards containing 35,189 rows")
    refs = {name: corpus / f"reference-{i}.jsonl" for i, name in enumerate(SUITES)}
    checkout = args.scorer.resolve()
    jobs = [(path, tolerant) for tolerant in (False, True) for path in inputs]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(score_one, checkout, root, path, refs, tolerant, args.workers)
            for path, tolerant in jobs
        ]
        trials = [future.result() for future in futures]
    rows, retained, strict_fields, tolerant_fields = compare_scores(get_archives(root))
    report = {
        "scorer_sha": git_sha(checkout),
        "input_sha256": {path.name: sha256(path) for path in inputs},
        "reference_sha256": {name: sha256(path) for name, path in refs.items()},
        "rows_per_mode": len(rows),
        "retained_per_mode": retained,
        "strict_fields": strict_fields,
        "tolerant_fields": tolerant_fields,
        "all_full_scored_rows_and_retained_ids_matched": True,
        "scoring_trials": trials,
    }
    (root / "prepared.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def git_sha(checkout):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()


def expected_review(rows):
    def priority(index):
        stats = rows[index][STATS]
        return -stats[RATIO], -stats[COUNT], index

    def gsm8k(index):
        return rows[index][STATS][BREAKDOWN]["suites"]["gsm8k"]

    rejected = sorted((i for i, row in enumerate(rows) if row[STATS][RATIO] > THRESHOLD), key=priority)
    reserved = sorted(
        (i for i in rejected if gsm8k(i)["ratio"] > THRESHOLD),
        key=lambda i: (-gsm8k(i)["ratio"], -gsm8k(i)["ngram_count"], i),
    )
    selected = set(reserved[:GSM8K_SEATS])
    for index in rejected:
        if len(selected) == BUDGET:
            break
        selected.add(index)
    output = [rows[index] for index in sorted(selected, key=priority)]
    assert len(output) == BUDGET
    return output


def match_layout(array, expected):
    if array.type.equals(expected):
        return array
    if not (pa.types.is_struct(array.type) and pa.types.is_struct(expected)):
        raise ValueError("Normalization permits reordered scores only")
    if {field.name for field in expected} != {field.name for field in array.type}:
        raise ValueError("Normalization requires identical score field names")
    return pa.StructArray.from_arrays(
        [match_layout(array.field(field.name), field.type) for field in expected],
        fields=list(expected),
        mask=array.is_null() if array.null_count else None,
    )


def rewrite(shards, directory):
    started = perf_counter()
    target = pq.read_schema(shards[0]).field(STATS)
    result = []
    read_bytes = written_bytes = rewritten_rows = 0
    for index, path in enumerate(shards):
        source = pq.ParquetFile(path)
        stats_index = source.schema_arrow.get_field_index(STATS)
        if source.schema_arrow.field(stats_index).type.equals(target.type):
            result.append(path)
            continue
        out = directory / f"normalized-{index:02}.parquet"
        schema = source.schema_arrow.set(stats_index, target).remove_metadata()
        with pq.ParquetWriter(out, schema) as writer:
            for group in range(source.num_row_groups):
                table = source.read_row_group(group)
                columns = [
                    pa.chunked_array([match_layout(chunk, target.type) for chunk in column.chunks])
                    if i == stats_index else column
                    for i, column in enumerate(table.columns)
                ]
                writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                rewritten_rows += table.num_rows
        read_bytes += path.stat().st_size
        written_bytes += out.stat().st_size
        result.append(out)
    return result, {
        "seconds": perf_counter() - started,
        "read_bytes": read_bytes,
        "written_bytes": written_bytes,
        "rewritten_rows": rewritten_rows,
    }


def validate_review(checkout, shards, directory, expected, *, union, mode):
    directory.mkdir(parents=True)
    expected_type = pq.read_schema(shards[0]).field(STATS).type
    rewritten = {"seconds": 0.0, "read_bytes": 0, "written_bytes": 0, "rewritten_rows": 0}
    if mode == "normalize":
        shards, rewritten = rewrite(shards, directory)
    output = directory / "queue.parquet"
    manifest = directory / "shards.json"
    base = [sys.executable, "-m", "tools.postprocess.contamination_review"]
    manifest_rc, manifest_elapsed = launch(
        checkout, [*base, "--shards", *map(str, shards), "--write-shard-manifest", str(manifest)],
        directory / "manifest.log",
    )
    if manifest_rc:
        raise RuntimeError(f"Manifest generation failed in {directory}")
    command = [
        *base, "--shard-manifest", str(manifest), "--output", str(output),
        "--budget", str(BUDGET), "--threshold", str(THRESHOLD),
        "--require-score-provenance", "--unique-id-key", "id",
        "--reserve-suite", "gsm8k", str(GSM8K_SEATS),
        "--payload-column", "id", "--payload-column", "text",
    ]
    if union:
        command.append("--union-payload-columns")
    review_rc, review_elapsed = launch(checkout, command, directory / "review.log")
    if mode == "reject":
        log = (directory / "review.log").read_text(encoding="utf-8")
        assert review_rc == 2 and "different score columns" in log and not output.exists(), log
        return {"rejected_mixed_layout": True, "return_code": review_rc}
    if review_rc:
        raise RuntimeError(f"Review failed in {directory}. See the review log.")
    queue = pq.read_table(output)
    if not queue.schema.field(STATS).type.equals(expected_type):
        raise AssertionError(f"Queue changed first input score layout in {directory}")
    if queue.to_pylist() != expected:
        raise AssertionError(f"Ordered full rows differ in {directory}")
    out_bytes = output.stat().st_size
    return {
        "seconds": rewritten["seconds"] + manifest_elapsed + review_elapsed,
        "normalization": rewritten,
        "manifest_seconds": manifest_elapsed,
        "review_seconds": review_elapsed,
        "queue_bytes": out_bytes,
        "queue_sha256": sha256(output),
    }


def benchmark(args):
    case = args.archives.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    archives = get_archives(case)
    rows, retained, _, _ = compare_scores(archives)
    expected = expected_review(rows)
    before = args.before.resolve()
    after = args.after.resolve() if args.after else None
    stages = {"normalized": before}
    if after:
        stages["native"] = after
    report = {
        "before_sha": git_sha(before),
        "after_sha": git_sha(after) if after else None,
        "preparation": json.loads((case / "prepared.json").read_text(encoding="utf-8")),
        "row_count": len(rows),
        "retained_count": retained,
        "review_budget": BUDGET,
        "review_matches_above_threshold_by_suite": {
            name: sum(row[STATS][BREAKDOWN]["suites"][name]["ratio"] > THRESHOLD for row in expected)
            for name in SUITES
        },
        "runs": [],
    }
    for first in ("strict", "tolerant"):
        second = "tolerant" if first == "strict" else "strict"
        shards = [archives[first if i % 2 == 0 else second][i] for i in range(len(archives[first]))]
        report[first] = {
            "input_sha256": [sha256(path) for path in shards],
            "input_bytes": sum(path.stat().st_size for path in shards),
            "unsupported_baseline": validate_review(
                before, shards, root / first / "baseline-reject", expected, union=True, mode="reject"
            ),
        }
        for pair in range(args.pairs):
            order = list(stages) if pair % 2 == 0 else list(reversed(stages))
            trial = {"first_layout": first, "pair": pair + 1, "order": order}
            for label in order:
                trial[label] = validate_review(
                    stages[label], shards, root / first / f"{pair + 1}-{label}", expected,
                    union=label == "native", mode="normalize" if label == "normalized" else "native",
                )
            report["runs"].append(trial)
            (root / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(first, pair + 1, [(label, trial[label]["seconds"]) for label in order], flush=True)
    for first in ("strict", "tolerant"):
        for label in stages:
            report[first][label + "_median_seconds"] = statistics.median(
                run[label]["seconds"] for run in report["runs"] if run["first_layout"] == first
            )
    (root / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="action", required=True)
    prep = stages.add_parser("prepare")
    for key in ("fixture", "scorer", "output"):
        prep.add_argument(f"--{key}", required=True, type=Path)
    prep.add_argument("--workers", type=int, default=2)
    prep.add_argument("--jobs", type=int, default=2)
    compare = stages.add_parser("compare")
    for key in ("archives", "before", "output"):
        compare.add_argument(f"--{key}", required=True, type=Path)
    compare.add_argument("--after", type=Path)
    compare.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score-cli"]:
        score_cli(sys.argv[2])
    else:
        main()

