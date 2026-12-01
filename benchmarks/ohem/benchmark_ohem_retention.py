"""Compare OHEM selector and JSONL export at the annotation-path crossover."""

import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import datasets
import numpy as np
import pyarrow as pa
from data_juicer.core.data import NestedDataset
from data_juicer.core.exporter import Exporter
from data_juicer.ops.selector import image_ohem_selector as module


def process_from_source(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selector = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ImageOHEMSelector")
    method = next(node for node in selector.body if isinstance(node, ast.FunctionDef) and node.name == "process")
    scope = dict(vars(module))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    return scope["process"]


def measure(method, dataset, keep, output):
    scored = []

    def score(model, samples, images, device):
        ids = [row["id"] for row in samples]
        scored.extend(ids)
        return ids

    selector = module.ImageOHEMSelector(score_fn=score, topk=keep, batch_size=256, device="cpu")
    start = perf_counter()
    result = method(selector, dataset)
    selected = perf_counter()
    Exporter.to_jsonl(result, str(output))
    completed = perf_counter()
    expected_ids = list(range(len(dataset) - 1, len(dataset) - 1 - keep, -1))
    if scored != list(range(len(dataset))) or list(result["id"]) != expected_ids:
        raise ValueError("Scoring or retained order differs from the expected order")
    digest = hashlib.sha256()
    with output.open("rb") as handle:
        for expected_id in expected_ids:
            line = handle.readline()
            row = json.loads(line)
            if row["id"] != expected_id or row["__dj__stats__"]["image_ohem_loss"] != expected_id:
                raise ValueError("Exported ID or loss differs from the expected result")
            digest.update(line)
        if handle.read(1):
            raise ValueError("Export contains extra rows")
    output.unlink()
    return {
        "selector_seconds": selected - start,
        "selector_export_seconds": completed - start,
        "output_sha256": digest.hexdigest(),
    }


def main(args):
    datasets.disable_caching()
    datasets.disable_progress_bars()
    arms = {
        "upstream": process_from_source(args.upstream),
        "previous": process_from_source(args.previous),
        "revised": module.ImageOHEMSelector.process,
    }
    report = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "datasets": datasets.__version__,
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
        },
        "input_rows": args.rows,
        "pairs": args.repeats,
        "cases": [],
    }
    with TemporaryDirectory(dir=args.output.parent) as folder:
        export = Path(folder) / "retained.jsonl"
        for width in (128, 4096):
            dataset = NestedDataset.from_dict(
                {
                    "id": list(range(args.rows)),
                    "text": ["x" * width] * args.rows,
                    "images": [[] for _ in range(args.rows)],
                    "__dj__stats__": [{"quality": i % 3} for i in range(args.rows)],
                }
            )
            for percent in (50, 51, 99, 100):
                keep = args.rows * percent // 100
                runs = {name: [] for name in arms}
                digest = None
                order = tuple(arms)
                for iteration in range(args.repeats + 1):
                    offset = iteration % len(order)
                    for name in order[offset:] + order[:offset]:
                        result = measure(arms[name], dataset, keep, export)
                        if digest is None:
                            digest = result["output_sha256"]
                        if result["output_sha256"] != digest:
                            raise ValueError(f"Export differs for {width} bytes, {percent}%, {name}")
                        if iteration:
                            runs[name].append(result)
                keys = ("selector_seconds", "selector_export_seconds")
                summary = {name: {key: median(run[key] for run in values) for key in keys} for name, values in runs.items()}
                report["cases"].append(
                    {"text_bytes": width, "retention_percent": percent, "sha256": digest, "runs": runs, "median": summary}
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(width, percent, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.rows < 100 or args.repeats < 1:
        parser.error("Use at least 100 rows and one measured repetition.")
    main(args)
