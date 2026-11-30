"""Replay native Ray MinHash shingle boundary cases through the public recipe."""

import argparse
import collections
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines


def make_groups(case):
    if case == "character":
        exact_width = [[f"{i:05x}"] for i in range(1024)]
        terminal = [[f"z{i:04x}{suffix}"] for i in range(512) for suffix in ("x", "y")]
        return exact_width + terminal
    if case == "space":
        return [["ab c tail"], ["a bc tail"], ["ALPHA! beta gamma", "alpha beta gamma"], ["other words"]]
    if case == "punctuation":
        return [["ab,c,tail"], ["a,bc,tail"], ["ALPHA!;beta,gamma", "alpha;beta,gamma"], ["other,words"]]
    return [["alpha beta"], ["delta epsilon"], ["gamma beta tail"]]


def make_sentencepiece(out):
    import sentencepiece as spm

    prefix = out / "fixture"
    spm.SentencePieceTrainer.Train(
        sentence_iterator=iter(["alpha beta gamma delta epsilon tail", "other words alpha epsilon"] * 10),
        model_prefix=prefix.as_posix(),
        model_type="word",
        vocab_size=32,
        hard_vocab_limit=False,
        num_threads=1,
        minloglevel=2,
    )
    return prefix.with_suffix(".model")


def worker(path):
    import ray

    ray.init(
        address="local",
        num_cpus=8,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        sys.argv = ["tools/process_data.py", "--config", str(path)]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        ray.shutdown()


def recipe_for(case, work, model):
    options = {
        "tokenization": case,
        "window_size": 5 if case == "character" else 2,
        "num_permutations": 64,
        "num_bands": 1,
        "num_rows_per_band": 64,
        "union_find_parallel_num": 2,
    }
    if case in ("space", "punctuation"):
        options["ignore_pattern"] = "!"
    if case == "sentencepiece":
        options["tokenizer_model"] = model.as_posix()
    return {
        "project_name": "native-minhash-shingle-boundaries",
        "dataset": {"configs": [{"type": "local", "path": (work.parent / "input.parquet").as_posix()}]},
        "export_path": (work / "retained.parquet").as_posix(),
        "export_type": "parquet",
        "executor_type": "ray",
        "ray_address": "auto",
        "work_dir": (work / "work").as_posix(),
        "job_id": work.name,
        "override_num_blocks": 12,
        "open_tracer": False,
        "auto_op_parallelism": False,
        "process": [{"ray_bts_minhash_cpp_deduplicator": options}],
    }


def run(args, case, checkout, out, groups, model):
    out.mkdir()
    config = out / "recipe.yaml"
    config.write_text(json.dumps(recipe_for(case, out, model), indent=2) + "\n", encoding="utf-8")
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "RAY_TMPDIR": str(out),
        "RAY_DEDUP_LOGS": "0",
        "PYTHONUTF8": "1",
    }
    log = out / "recipe.log"
    with log.open("wb") as stream:
        run = subprocess.run(
            [sys.executable, __file__, "--worker", str(config)],
            cwd=checkout,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    messages = log.read_text(encoding="utf-8", errors="replace")
    if run.returncode:
        if case == "sentencepiece" and "expected a bytes-like object, str found" in messages:
            return {"status": "sentencepiece_join_type_error"}
        raise RuntimeError(f"Unexpected exit {run.returncode}. See {log}.")
    exported = pq.read_table(out / "retained.parquet").to_pylist()
    counts = collections.Counter(row["group"] for row in exported)
    oracle = all(row["text"] in groups[row["group"]] for row in exported) and counts == {
        i: 1 for i in range(len(groups))
    }
    result = {
        "status": "ok",
        "matches_group_oracle": oracle,
        "retained_rows": len(exported),
        "missing_groups": len(groups) - len(counts),
        "retained_multiset_sha256": checksum(sorted(document_lines(exported))),
        "checkpoints_cleaned": not list((out / "work").glob("**/.tmp/**/*.parquet")),
    }
    if case == "character":
        result["retained_exact_width"] = sum(row["group"] < 1024 for row in exported)
        result["retained_terminal_window"] = len(exported) - result["retained_exact_width"]
    return result


def main(args):
    args.output.mkdir(parents=True)
    model = make_sentencepiece(args.output)
    results = {}
    for case in args.case or ("character", "space", "punctuation", "sentencepiece"):
        base = args.output / case
        base.mkdir()
        groups = make_groups(case)
        rows = [{"group": i, "text": text} for i, group in enumerate(groups) for text in group for _ in range(4)]
        source = base / "input.parquet"
        pq.write_table(pa.Table.from_pylist(rows), source, row_group_size=1024)
        runs = {}
        for arm, checkout in (("before", args.before), ("after", args.after)):
            runs[arm] = run(args, case, checkout, base / arm, groups, model)
            print(case, arm, json.dumps(runs[arm]), flush=True)
        assert runs["after"]["matches_group_oracle"] and runs["after"]["checkpoints_cleaned"], case
        assert not runs["before"].get("matches_group_oracle", False), case
        results[case] = {
            "input_rows": len(rows),
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "expected_groups": len(groups),
            "runs": runs,
        }
        (args.output / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output", "worker"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve())
    parser.add_argument("--case", action="append", choices=("character", "space", "punctuation", "sentencepiece"))
    parser.add_argument("--extra-pythonpath", type=lambda value: Path(value).resolve(), action="append", default=[])
    options = parser.parse_args()
    if options.worker:
        worker(options.worker)
    elif all((options.before, options.after, options.output)):
        main(options)
    else:
        parser.error("Provide --before, --after, and --output")
