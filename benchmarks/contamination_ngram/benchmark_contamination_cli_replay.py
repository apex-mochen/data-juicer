"""Replay the same score-to-review job through both Data-Juicer CLI executors."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256


def parquet_rows(path):
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    return pq.read_table(files).to_pylist()


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def evidence_command(args, manifests, output):
    return [
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--shard-manifest",
        *map(str, manifests),
        "--reference",
        str(args.reference),
        "--output",
        str(output),
        "--budget",
        str(args.budget),
        "--candidate-window",
        str(args.budget * 8),
        "--threshold",
        "0.3",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
        "--require-score-provenance",
        *(["--require-reference-provenance"] if args.require_reference_provenance else []),
    ]


def run_job(args, name, checkout, run, inputs, env):
    job = run / name
    job.mkdir()
    retained = job / "retained.parquet"
    scored = job / "scored.parquet"
    ray = name != "default"
    manifest = scored / "manifest.json" if ray else job / "manifest.json"
    evidence = job / "evidence.parquet"
    scorer = {
        "benchmark_path": args.reference.as_posix(),
        "threshold": 0.3,
        "ngram_size": 13,
        "record_score_provenance": True,
        "batch_mode": True,
        "batch_size": 256,
        "num_proc": args.workers,
        "stats_export_path": scored.as_posix(),
        "stats_export_columns": ["id", "text"],
    }
    if ray:
        scorer.update(stats_export_manifest=True, stats_export_reuse_scored=True)
    if args.require_reference_provenance:
        scorer["record_reference_provenance"] = True
    recipe = job / "recipe.yaml"
    recipe.write_text(
        json.dumps(
            {
                "project_name": "contamination-cli-replay",
                "job_id": name,
                "executor_type": "ray" if ray else "default",
                "ray_address": "local",
                "dataset": {"configs": [{"type": "local", "path": inputs.as_posix()}]},
                "override_num_blocks": len(args.inputs),
                "load_dataset_kwargs": {"num_proc": 1},
                "export_path": retained.as_posix(),
                "export_type": "parquet",
                "work_dir": job.as_posix(),
                "np": args.workers,
                "auto_op_parallelism": False,
                "use_cache": False,
                "process": [{"benchmark_contamination_filter": scorer}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    stages = {}
    env = env | {"PYTHONPATH": os.pathsep.join(filter(None, (str(checkout), os.environ.get("PYTHONPATH"))))}

    def cli(stage, *command):
        stages[stage] = measure_cli([sys.executable, *command], checkout, env, job / f"{stage}.log")

    cli("score", "tools/process_data.py", "--config", str(recipe))
    if not ray:
        cli(
            "manifest",
            "-m",
            "tools.postprocess.contamination_review",
            "--shards",
            str(scored),
            "--write-shard-manifest",
            str(manifest),
        )
    cli("review", *evidence_command(args, [manifest], evidence))
    shard_paths = [manifest.parent / entry["path"] for entry in json.loads(manifest.read_text("utf-8"))["shards"]]
    evidence_table = pq.read_table(evidence)
    if args.require_reference_provenance:
        verified = json.loads(evidence_table.schema.metadata[b"reference_evidence"])
        if len(verified.get("score_reference_provenance", "")) != 64:
            raise RuntimeError(f"missing verified reference digest in {evidence}")
    outputs = {
        "scores": pq.read_table(shard_paths).to_pylist(),
        "retained": parquet_rows(retained),
        "review": evidence_table.to_pylist(),
    }
    seconds = sum(stage["seconds"] for stage in stages.values())
    metrics = {
        "stages": stages,
        "seconds": seconds,
        "rows_per_second": len(outputs["scores"]) / seconds,
        "retained_bytes": (
            sum(path.stat().st_size for path in retained.rglob("*.parquet"))
            if retained.is_dir()
            else retained.stat().st_size
        ),
        "retained_columns": list(outputs["retained"][0]) if outputs["retained"] else [],
        "outputs": {key: {"rows": len(rows), "ordered_sha256": digest(rows)} for key, rows in outputs.items()},
    }
    print(f"{run.name} {name}: {seconds:.3f}s, {metrics['rows_per_second']:.1f} rows/s", flush=True)
    return metrics, outputs


def verify_mixed_executor_review(args, run, env):
    default = pq.read_table(run / "default" / "evidence.parquet")
    ray = pq.read_table(run / "ray" / "evidence.parquet")
    if not default.equals(ray, check_metadata=True):
        raise RuntimeError("bound evidence physical schema or metadata differs across executors")
    mixed = run / "mixed.parquet"
    manifests = [run / "default" / "manifest.json", run / "ray" / "scored.parquet" / "manifest.json"]
    command = [sys.executable, *evidence_command(args, manifests, mixed)]
    env = env | {"PYTHONPATH": os.pathsep.join(filter(None, (str(args.checkout), os.environ.get("PYTHONPATH"))))}
    metrics = measure_cli(command, args.checkout, env, run / "mixed.log")
    if not pq.read_table(mixed).equals(default, check_metadata=True):
        raise RuntimeError("combined manifests changed the deduplicated review queue")
    proof = json.loads(default.schema.metadata[b"reference_evidence"])
    return metrics | {
        "ordered_queue_and_schema_equal": True,
        "certified_candidate_window": proof["certified_candidate_window"],
        "verified_reference_provenance": proof["score_reference_provenance"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--compare-ray-checkout", type=Path)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--object-store-mib", type=int, default=1024)
    parser.add_argument("--budget", type=int, default=319)
    parser.add_argument("--require-reference-provenance", action="store_true")
    args = parser.parse_args()
    args.checkout = args.checkout.resolve()
    args.reference = args.reference.resolve()
    args.output = args.output.resolve()
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True)
    for index, source in enumerate(args.inputs):
        shutil.copyfile(source, inputs / f"input-{index:04d}.parquet")
    input_columns = pq.read_schema(inputs / "input-0000.parquet").names
    env = os.environ | {
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(args.output / "hf-datasets"),
        "OPENBLAS_NUM_THREADS": "1",
        "RAY_DATA_DISABLE_PROGRESS_BARS": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_OVERRIDE_RESOURCES": json.dumps(
            {
                "CPU": args.workers,
                "object_store_memory": args.object_store_mib * 2**20,
            }
        ),
    }
    checkouts = {"ray": args.checkout, "default": args.checkout}
    if args.compare_ray_checkout:
        checkouts = {"ray": args.checkout, "ray_fixed": args.compare_ray_checkout.resolve()}
    report = {
        "checkouts": {
            key: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
            for key, path in checkouts.items()
        },
        "inputs": [sha256(path) for path in args.inputs],
        "reference": sha256(args.reference),
        "workers": args.workers,
        "budget": args.budget,
        "require_reference_provenance": args.require_reference_provenance,
        "object_store_mib": args.object_store_mib,
        "rounds": [],
    }
    for index in range(args.repeats):
        run = args.output / f"round-{index}"
        run.mkdir()
        metrics, outputs = {}, {}
        order = list(checkouts) if index % 2 == 0 else list(reversed(checkouts))
        for name in order:
            metrics[name], outputs[name] = run_job(args, name, checkouts[name], run, inputs, env)
        before, after = checkouts
        parity = {}
        for key, expected in outputs[before].items():
            actual = outputs[after][key]
            parity[key] = {
                "ordered_rows_equal": expected == actual,
                "id_sorted_rows_equal": sorted(expected, key=lambda row: row["id"])
                == sorted(actual, key=lambda row: row["id"]),
                "same_id_count": len({row["id"] for row in expected} & {row["id"] for row in actual}),
            }
        retained_payloads = [
            [tuple(row[column] for column in input_columns) for row in outputs[name]["retained"]] for name in checkouts
        ]
        parity["retained"]["ordered_input_payload_equal"] = retained_payloads[0] == retained_payloads[1]
        record = {"order": order, "metrics": metrics, "parity": parity}
        if args.require_reference_provenance and not args.compare_ray_checkout:
            record["mixed_executor_review"] = verify_mixed_executor_review(args, run, env)
        report["rounds"].append(record)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(parity), flush=True)


if __name__ == "__main__":
    main()
