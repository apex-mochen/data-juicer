"""Reproduce the OHEM retention comparison through the real image CLI path."""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from ohem_rgb_score import features, losses

TIMINGS = ("cli_seconds", "operator_seconds", "process_export_seconds", "export_seconds", "other_cli_seconds")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stage_times(log, cli_seconds):
    text = log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"OP \[image_ohem_selector\] Done in ([\d.]+)s", text)
    if not match:
        raise ValueError(f"Missing operator timing in {log}")
    lines = text.splitlines()
    markers = ("Processing data with DAG monitoring", "Exporting dataset to disk...", "EVENT[job_complete]")
    processing, exporting, completed = (
        datetime.fromisoformat(next(line[:23] for line in lines if marker in line)) for marker in markers
    )
    process_export = (completed - processing).total_seconds()
    return {
        "cli_seconds": cli_seconds,
        "operator_seconds": float(match[1]),
        "process_export_seconds": process_export,
        "export_seconds": (completed - exporting).total_seconds(),
        "other_cli_seconds": cli_seconds - process_export,
    }


def prepare(source, output, training_count, evaluation_count, text_bytes):
    rows = pq.read_table(source, columns=["img", "label"]).slice(0, training_count + evaluation_count).to_pylist()
    if len(rows) != training_count + evaluation_count:
        raise ValueError("Source does not contain enough rows")
    labels = np.asarray([row["label"] for row in rows])
    vectors = []
    images = output / "images"
    images.mkdir()
    evaluate = []
    for index, row in enumerate(rows):
        data = row["img"]["bytes"]
        with Image.open(io.BytesIO(data)) as image:
            vectors.append(features(image))
        if index >= training_count:
            filename = images / f"{index}.png"
            filename.write_bytes(data)
            evaluate.append(
                {"id": index, "label": row["label"], "images": [filename.as_posix()], "text": "x" * text_bytes}
            )
    x = np.stack(vectors)
    train_labels = labels[:training_count]
    centroids = np.stack([x[:training_count][train_labels == label].mean(axis=0) for label in range(10)])
    centroids_path = output / "centroids.npy"
    np.save(centroids_path, centroids, allow_pickle=False)
    reference = dict(
        zip((row["id"] for row in evaluate), losses(centroids, x[training_count:], labels[training_count:]))
    )
    fixtures = {}
    for name, ordered in (("native", evaluate), ("reverse", sorted(evaluate, key=lambda row: reference[row["id"]]))):
        path = output / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(ordered), path)
        fixtures[name] = (path, ordered)
    return fixtures, centroids_path, reference


def run(checkout, source, centroids, work, keep, expected, reference):
    work.mkdir()
    export = work / "retained.jsonl"
    recipe = {
        "project_name": "ohem-image-retention",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "load_dataset_kwargs": {"num_proc": 1},
        "export_path": export.as_posix(),
        "work_dir": work.as_posix(),
        "job_id": work.name,
        "np": 1,
        "auto_op_parallelism": False,
        "use_cache": False,
        "process": [
            {
                "image_ohem_selector": {
                    "score_file": Path(__file__).with_name("ohem_rgb_score.py").as_posix(),
                    "model_kwargs": {"centroids_file": centroids.as_posix()},
                    "device": "cpu",
                    "batch_size": 256,
                    "topk": keep,
                }
            }
        ],
    }
    config = work / "job.json"
    config.write_text(json.dumps(recipe), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(checkout), "HF_DATASETS_CACHE": str(work.parent / "reader-cache")}
    log = work / "cli.log"
    with log.open("wb") as local_log:
        started = perf_counter()
        result = subprocess.run(
            [sys.executable, "tools/process_data.py", "--config", str(config)],
            cwd=checkout,
            env=env,
            stdout=local_log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        wall = perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"CLI failed for {work.name}. See {log}.")
    stats = export.with_stem("retained_stats")
    with export.open("rb") as retained, stats.open("rb") as losses_file:
        for expected_id in expected:
            row = json.loads(retained.readline())
            got = json.loads(losses_file.readline())["__dj__stats__"]["image_ohem_loss"]
            if row["id"] != expected_id or not math.isclose(got, reference[expected_id], abs_tol=2e-14, rel_tol=0):
                raise ValueError(f"Unexpected retained ID or loss in {work.name}")
        if retained.read(1) or losses_file.read(1):
            raise ValueError(f"Extra retained rows or losses in {work.name}")
    checksums = {"retained": digest(export), "stats": digest(stats)}
    export.unlink()
    stats.unlink()
    return {**stage_times(log, wall), "sha256": checksums}


def main(args):
    args.output.mkdir(parents=True)
    fixtures, centroids, reference = prepare(args.source, args.output, args.training, args.rows, 4096)
    checkouts = {name: args.checkouts / name for name in ("upstream", "previous", "revised")}
    report = {
        "source_sha256": digest(args.source),
        "fixture_sha256": {key: digest(value[0]) for key, value in fixtures.items()},
        "centroids_sha256": digest(centroids),
        "training_rows": args.training,
        "input_rows": args.rows,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "cases": {},
    }
    for order, percent in (("native", 50), ("native", 99), ("reverse", 99)):
        path, rows = fixtures[order]
        keep = args.rows * percent // 100
        case = f"{order}-{percent}"
        expected = [row["id"] for row in sorted(rows, key=lambda row: reference[row["id"]], reverse=True)[:keep]]
        warmup = run(checkouts["upstream"], path, centroids, args.output / f"{case}-warmup", keep, expected, reference)
        runs = {name: [] for name in checkouts}
        arms = tuple(checkouts)
        for repeat in range(args.repeats):
            offset = repeat % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                job = f"{case}-{repeat}-{arm}"
                result = run(checkouts[arm], path, centroids, args.output / job, keep, expected, reference)
                if result["sha256"] != warmup["sha256"]:
                    raise ValueError(f"JSONL differs for {job}")
                runs[arm].append(result)
                print(job, result["cli_seconds"], result["operator_seconds"], flush=True)
        summary = {arm: {key: median(row[key] for row in values) for key in TIMINGS} for arm, values in runs.items()}
        report["cases"][case] = {"runs": runs, "median": summary, "warmup": warmup}
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "checkouts"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--training", type=int, default=2000)
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--repeats", type=int, default=3)
    main(parser.parse_args())
