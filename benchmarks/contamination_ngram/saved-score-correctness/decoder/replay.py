"""Compare the archived-score review CLI against stored JSON and HF Dataset predicates."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_digest(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def partition(scores, threshold):
    # Same train predicate, expressed independently of the review code.
    kept = [i for i, row in enumerate(scores) if row["contamination_ratio"] <= threshold]
    rejected = [i for i, row in enumerate(scores) if not row["contamination_ratio"] <= threshold]

    def order(i):
        ratio = scores[i]["contamination_ratio"]
        return (math.inf if math.isnan(ratio) else -ratio, -scores[i]["contamination_ngram_count"], i)

    return kept, sorted(rejected, key=order)


def run_command(repo, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
    command = [sys.executable, str(repo / "tools/postprocess/contamination_review.py"), *map(str, args)]
    start = time.perf_counter()
    subprocess.run(command, cwd=repo, env=env, capture_output=True, check=True)
    return time.perf_counter() - start


def replay_training_filter(args, source, retained_ids):
    sys.path.insert(0, str(args.train_checkout))
    from data_juicer.core.data import NestedDataset
    from data_juicer.ops import base_op
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    if args.cpu_no_model_cleanup:
        from data_juicer.utils.model_utils import MODEL_ZOO

        def assert_empty_model_registry():
            assert not MODEL_ZOO

        base_op.free_models = assert_empty_model_registry
    suites = {f"suite_{i}": str(args.reference_dir / f"reference-{i}.jsonl") for i in range(4)}
    start = time.perf_counter()
    op = BenchmarkContaminationFilter(
        benchmark_suites=suites, ngram_size=13, threshold=args.threshold, auto_op_parallelism=False, num_proc=1
    )
    dataset = op.run(NestedDataset(source)).select_columns([args.id_key])
    actual_ids = list(dataset[args.id_key])
    seconds = time.perf_counter() - start
    assert actual_ids == retained_ids
    return {
        "commit": subprocess.check_output(
            ["git", "-C", str(args.train_checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "seconds": seconds,
        "rows": len(actual_ids),
        "ordered_ids_sha256": id_digest(actual_ids),
        "assert_empty_model_registry_instead_of_cuda_cleanup": args.cpu_no_model_cleanup,
    }


def verify(args):
    source = pq.read_table(args.scores)
    ids = source[args.id_key].to_pylist()
    assert len(set(ids)) == len(ids), "fixture IDs must be unique"
    stats = "__dj__stats__"
    raw = source[stats].to_pylist()
    assert isinstance(raw[0], str), source.schema
    stored = list(map(json.loads, raw))
    # Exercise Dataset decoding of the actual exported Arrow extension field.
    hf = Dataset(source.select([stats]))
    decoded = [row for batch in hf.iter(batch_size=1024) for row in batch[stats]]
    retained_ids = pq.read_table(args.retained, columns=[args.id_key])[args.id_key].to_pylist()
    expected = {"stored": partition(stored, args.threshold), "datasets": partition(decoded, args.threshold)}
    assert retained_ids == [ids[i] for i in expected["datasets"][0]]
    added = sorted(set(expected["datasets"][1]) - set(expected["stored"][1]))
    missing = sorted(set(expected["stored"][1]) - set(expected["datasets"][1]))

    def by_id(positions):
        return [ids[i] for i in positions]

    def overlap(budget):
        left, right = [expected[m][1][:budget] for m in ("stored", "datasets")]
        return {
            "set_overlap": len(set(left).intersection(right)),
            "same_positions": sum(a == b for a, b in zip(left, right)),
            "identical_order": left == right,
        }

    observations = {
        "additional_datasets_rejections": len(added),
        "additional_stored_rejections": len(missing),
        "additional_datasets_rejections_in_input_order_sha256": id_digest(by_id(added)),
        "numeric_pairs": sorted(
            {(stored[i]["contamination_ratio"], decoded[i]["contamination_ratio"]) for i in added + missing}
        ),
        "budget_overlap": overlap(args.budget),
        "full_overlap": overlap(len(ids)),
    }
    result = {
        "input_sha256": digest(args.scores),
        "retained_sha256": digest(args.retained),
        "schema_type": str(source.schema.field(stats).type),
        "input_rows": len(ids),
        "training_retained_rows": len(retained_ids),
        "ordered_training_retained_ids_sha256": id_digest(retained_ids),
        "threshold": args.threshold,
        "budget": args.budget,
        "environment": {
            "python": platform.python_version(),
            **{k: importlib.metadata.version(k) for k in ("datasets", "pyarrow", "pandas")},
        },
        "oracles": {
            mode: {
                "rejected": len(rejected),
                "kept": len(kept),
                "ordered_rejected_ids_sha256": id_digest(by_id(rejected)),
                "ordered_budget_ids_sha256": id_digest(by_id(rejected[: args.budget])),
            }
            for mode, (kept, rejected) in expected.items()
        },
        "differences": observations,
        "cli": {},
    }
    if args.train_checkout:
        result["same_file_filter_run"] = replay_training_filter(args, source, retained_ids)
    versions = [("before", args.baseline, "stored", [])]
    if args.candidate:
        versions.extend(
            [
                ("default", args.candidate, "stored", []),
                ("stdlib", args.candidate, "stored", ["--json-score-decoder", "stdlib"]),
                ("datasets", args.candidate, "datasets", ["--json-score-decoder", "datasets"]),
            ]
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, repo, mode, flags in versions:
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        script = repo / "tools/postprocess/contamination_review.py"
        script_sha = digest(script)
        manifest = args.out / f"{name}-manifest.json"
        manifest_seconds = run_command(repo, ["--shards", args.scores, "--write-shard-manifest", manifest])
        actual = {"commit": revision, "cli_sha256": script_sha, "manifest_seconds": manifest_seconds, "trials": {}}
        for budget in (args.budget, len(ids)):
            positions = expected[mode][1][:budget]
            expected_rows = source.take(pa.array(positions, type=pa.int64()))
            for api, inputs in (("paths", ["--shards", args.scores]), ("manifest", ["--shard-manifest", manifest])):
                trial_name = f"{api}-budget-{budget}"
                output = args.out / f"{name}-{trial_name}.parquet"
                seconds = run_command(
                    repo, [*inputs, "--output", output, "--budget", budget, "--threshold", args.threshold, *flags]
                )
                table = pq.read_table(output)
                assert table.schema.equals(source.schema, check_metadata=True), trial_name
                assert table.equals(expected_rows), (name, trial_name, len(table), len(expected_rows))
                actual["trials"][trial_name] = {"rows": len(table), "seconds": seconds, "file_sha256": digest(output)}
        assert digest(script) == script_sha, "review source changed during the replay"
        result["cli"][name] = actual
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("oracles", "differences")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "retained", "baseline", "candidate", "out"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=name != "candidate")
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--id-key", default="id")
    parser.add_argument("--train-checkout", type=lambda value: Path(value).resolve())
    parser.add_argument("--reference-dir", type=lambda value: Path(value).resolve())
    parser.add_argument("--cpu-no-model-cleanup", action="store_true")
    args = parser.parse_args()
    if bool(args.train_checkout) != bool(args.reference_dir):
        parser.error("--train-checkout and --reference-dir must be specified together")
    verify(args)
