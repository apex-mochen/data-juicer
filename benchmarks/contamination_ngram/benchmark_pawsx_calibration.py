"""Calibrate a contamination filter on PAWS-X and replay held-out Ray scoring and review."""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multisuite_review import COUNT, RATIO, STATS
from benchmark_ngram_cli import measure_cli, sha256
from benchmark_review_suite_reservations import review

LANGUAGES = ("en", "zh")
GRAM_SIZES = (5, 8, 13, 20)
BASELINE = (13, 0.3)
MAX_DEV_FPR = 0.1
BUDGET = 319
ZH_RESERVATION = 80
SEED = 431


@dataclass(frozen=True)
class Pair:
    row_id: str
    language: str
    anchor: str
    query: str
    label: bool
    kind: str = "annotated"


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def read_pairs(root, split):
    paths = [root / f"{language}-{split}.parquet" for language in LANGUAGES]
    result = []
    for language, path in zip(LANGUAGES, paths, strict=True):
        for index, row in enumerate(pq.read_table(path).to_pylist()):
            anchor, query = normalize(row["sentence1"]), normalize(row["sentence2"])
            label = int(row["label"])
            assert anchor and query and label in (0, 1)
            result.append(Pair(f"{split}-{language}-{index:05}", language, anchor, query, bool(label)))
    return result


def prepare(rows):
    references = sorted({row.anchor for row in rows})
    reference_set = set(references)
    # A negative pair whose query appears verbatim anywhere in the pool cannot
    # function as a negative control for pooled contamination.
    queries = [row for row in rows if row.label or row.query not in reference_set]
    ambiguous_exact_negatives = len(rows) - len(queries)
    for language in LANGUAGES:
        anchors = sorted(
            {row.anchor for row in rows if row.language == language and len(row.anchor) >= max(GRAM_SIZES)}
        )
        random.Random(SEED).shuffle(anchors)
        queries.extend(
            Pair(f"exact-{language}-{i:02}", language, text, text, True, "exact") for i, text in enumerate(anchors[:80])
        )
    random.Random(SEED).shuffle(queries)
    return references, queries, ambiguous_exact_negatives


def grams(text, n):
    return {text[start : start + n] for start in range(len(text) - n + 1)}


def scores(rows, references, n, *, paired=False):
    index = {value for text in references for value in grams(text, n)}
    results = {}
    for row in rows:
        source = grams(row.anchor, n) if paired else index
        query = grams(row.query, n)
        count = len(query & source)
        results[row.row_id] = (count / len(query) if query else 0.0, count)
    return results


def confusion(rows, selected):
    positives = {row.row_id for row in rows if row.label}
    negatives = {row.row_id for row in rows if not row.label}
    tp, fp = len(positives & selected), len(negatives & selected)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": len(positives) - tp,
        "true_negatives": len(negatives) - fp,
        "recall": tp / len(positives) if positives else None,
        "false_positive_rate": fp / len(negatives) if negatives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
    }


def metrics(rows, selected):
    annotated = [row for row in rows if row.kind == "annotated"]
    exact = {row.row_id for row in rows if row.kind == "exact"}
    return {
        "annotated_all": confusion(annotated, selected),
        "annotated_by_language": {
            language: confusion([row for row in annotated if row.language == language], selected)
            for language in LANGUAGES
        },
        "inserted_exact_selected": len(exact & selected),
        "inserted_exact_total": len(exact),
        "selected_by_language": {
            language: sum(row.language == language and row.row_id in selected for row in rows) for language in LANGUAGES
        },
        "selected": len(selected),
    }


def calibrate(rows, references):
    masks = {
        (language, label): np.array(
            [row.language == language and row.label == label and row.kind == "annotated" for row in rows]
        )
        for language in LANGUAGES
        for label in (False, True)
    }
    grid = []
    for n in GRAM_SIZES:
        observed = scores(rows, references, n)
        ratios = np.array([observed[row.row_id][0] for row in rows])
        for i in range(100):
            threshold = i / 100
            selected = ratios > threshold
            fpr = max(float(np.mean(selected[masks[language, False]])) for language in LANGUAGES)
            recall = mean(float(np.mean(selected[masks[language, True]])) for language in LANGUAGES)
            if fpr <= MAX_DEV_FPR:
                grid.append((recall, -fpr, n, threshold))
    recall, neg_fpr, n, threshold = max(grid)
    return (n, threshold), {"macro_recall": recall, "worst_language_fpr": -neg_fpr}


def score_ray(args):
    import ray

    from data_juicer.core.data.ray_dataset import RayDataset
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    ray.init(address="local", num_cpus=2, include_dashboard=False, logging_level="ERROR")
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        for index, path in enumerate(args.inputs):
            dataset = RayDataset(ray.data.read_parquet(path.as_posix()), auto_op_parallelism=False)
            op = BenchmarkContaminationFilter(
                benchmark_path=args.reference.as_posix(),
                ngram_size=args.ngram,
                threshold=args.threshold,
                num_proc=2,
                batch_mode=True,
                batch_size=256,
                index_cache_dir=(args.output / "index-cache").as_posix(),
                record_score_provenance=True,
                stats_export_path=(args.output / f"job-{index}.parquet").as_posix(),
                stats_export_columns=["id", "text", "language"],
                stats_export_reuse_scored=True,
                stats_export_manifest=True,
            )
            dataset.process(op).data.write_parquet((args.output / f"retained-{index}.parquet").as_posix())
    finally:
        ray.shutdown()


def native_replay(args, rows, references, reference_file, inputs, settings):
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join(filter(None, (os.environ.get("PYTHONPATH"), str(args.checkout)))),
        "DJ_EXECUTOR_TYPE": "ray",
        "RAY_DATA_DISABLE_PROGRESS_BARS": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
    }
    runs = []
    for repeat in range(args.repeats):
        modes = list(settings)
        if repeat % 2:
            modes.reverse()
        for mode in modes:
            n, threshold = settings[mode]
            session = args.output / f"round-{repeat}-{mode}"
            session.mkdir()
            ray_stats = measure_cli(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--score-worker",
                    "--output",
                    str(session),
                    "--reference",
                    str(reference_file),
                    "--ngram",
                    str(n),
                    "--threshold",
                    str(threshold),
                    "--inputs",
                    *map(str, inputs),
                ],
                args.checkout,
                environment,
                session / "ray.log",
            )
            manifests = [session / f"job-{i}.parquet" / "manifest.json" for i in range(len(inputs))]
            review_stats, queue = review(
                args.checkout,
                session,
                "review",
                manifests,
                BUDGET,
                {},
                unique_id_key="id",
                payload_columns=["id", "text", "language"],
                use_manifests=True,
                threshold=threshold,
            )
            files = [
                manifest.parent / entry["path"]
                for manifest in manifests
                for entry in json.loads(manifest.read_bytes())["shards"]
            ]
            native = pq.read_table(files, columns=["id", STATS]).to_pylist()
            assert [record["id"] for record in native] == [row.row_id for row in rows]
            oracle = scores(rows, references, n)
            assert all((row[STATS][RATIO], row[STATS][COUNT]) == oracle[row["id"]] for row in native)
            eligible = {record["id"] for record in native if record[STATS][RATIO] > threshold}
            kept = [
                row_id
                for i in range(len(inputs))
                for row_id in pq.read_table(session / f"retained-{i}.parquet", columns=["id"])["id"].to_pylist()
            ]
            assert kept == [row.row_id for row in rows if row.row_id not in eligible]
            ranked_all = sorted(
                (i for i, row in enumerate(rows) if row.row_id in eligible),
                key=lambda i: (-oracle[rows[i].row_id][0], -oracle[rows[i].row_id][1], i),
            )
            queued = queue["id"].to_pylist()
            assert queued == [rows[i].row_id for i in ranked_all[:BUDGET]]
            seconds = ray_stats["seconds"] + review_stats["seconds"]
            grouped_stats, grouped_queue = review(
                args.checkout,
                session,
                "review-zh-reservation",
                manifests,
                BUDGET,
                {},
                unique_id_key="id",
                payload_columns=["id", "text", "language"],
                use_manifests=True,
                threshold=threshold,
                group_key="language",
                group_reservations={"zh": ZH_RESERVATION},
            )
            chosen = set([i for i in ranked_all if rows[i].language == "zh"][:ZH_RESERVATION])
            for i in ranked_all:
                if len(chosen) == BUDGET:
                    break
                chosen.add(i)
            grouped = grouped_queue["id"].to_pylist()
            assert grouped == [rows[i].row_id for i in ranked_all if i in chosen]
            value = {
                "repeat": repeat,
                "mode": mode,
                "ngram": n,
                "threshold": threshold,
                "ray": ray_stats,
                "review": review_stats,
                "end_to_end_seconds": seconds,
                "end_to_end_rows_per_second": len(rows) / seconds,
                "pooled_detection": metrics(rows, eligible),
                "pooled_review": metrics(rows, set(queued)),
                "pooled_review_with_zh_reservation": metrics(rows, set(grouped)),
                "review_with_zh_reservation_seconds": grouped_stats["seconds"],
            }
            runs.append(value)
            print(json.dumps(value, ensure_ascii=False), flush=True)
    return runs


def benchmark(args):
    validation = read_pairs(args.corpus, "validation")
    heldout = read_pairs(args.corpus, "test")
    heldout_texts = {text for row in heldout for text in (row.anchor, row.query)}
    isolated = [row for row in validation if row.anchor not in heldout_texts and row.query not in heldout_texts]
    dev_refs, dev_rows, dev_ambiguous = prepare(isolated)
    test_refs, test_rows, test_ambiguous = prepare(heldout)
    calibrated, dev_objective = calibrate(dev_rows, dev_refs)
    settings = {"baseline": BASELINE, "calibrated": calibrated}
    paired = {}
    for mode, (n, threshold) in settings.items():
        # PAWS-X labels are ground truth for the supplied pairs only.
        paired_scores = scores(heldout, (), n, paired=True)
        paired[mode] = metrics(heldout, {row_id for row_id, (ratio, _) in paired_scores.items() if ratio > threshold})

    args.output.mkdir(parents=True)
    ref = args.output / "reference.jsonl"
    with ref.open("w", encoding="utf-8", newline="\n") as output:
        for text in test_refs:
            output.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    inputs = []
    for index in range(4):
        lo, hi = index * len(test_rows) // 4, (index + 1) * len(test_rows) // 4
        path = args.output / f"input-{index:02}.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [{"id": row.row_id, "text": row.query, "language": row.language} for row in test_rows[lo:hi]]
            ),
            path,
        )
        inputs.append(path)
    runs = native_replay(args, test_rows, test_refs, ref, inputs, settings)
    summary = {}
    for mode in settings:
        group = [run for run in runs if run["mode"] == mode]
        for key in ("pooled_detection", "pooled_review", "pooled_review_with_zh_reservation"):
            assert all(run[key] == group[0][key] for run in group)
        summary[mode] = {
            "median_end_to_end_seconds": median(run["end_to_end_seconds"] for run in group),
            "median_end_to_end_rows_per_second": median(run["end_to_end_rows_per_second"] for run in group),
            "pooled_detection": group[0]["pooled_detection"],
            "pooled_review": group[0]["pooled_review"],
            "pooled_review_with_zh_reservation": group[0]["pooled_review_with_zh_reservation"],
            "median_review_with_zh_reservation_seconds": median(
                run["review_with_zh_reservation_seconds"] for run in group
            ),
            "designated_pair_detection": paired[mode],
        }
    report = {
        "integration_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
        ).strip(),
        "source_sha256": {
            path.name: sha256(path)
            for path in sorted(args.corpus.glob("*.parquet"))
            if path.stem in {f"{lang}-{split}" for lang in LANGUAGES for split in ("validation", "test")}
        },
        "validation_rows_removed_for_heldout_text_overlap": len(validation) - len(isolated),
        "validation_negative_pairs_excluded_for_verbatim_pool_overlap": dev_ambiguous,
        "heldout_negative_pairs_excluded_for_verbatim_pool_overlap": test_ambiguous,
        "validation_rows": len(dev_rows),
        "heldout_rows": len(test_rows),
        "heldout_references": len(test_refs),
        "validation_policy": {"max_per_language_negative_hit_rate": MAX_DEV_FPR, **dev_objective},
        "settings": {name: {"char_ngram": n, "threshold": t} for name, (n, t) in settings.items()},
        "review_budget": BUDGET,
        "reserved_zh_seats": ZH_RESERVATION,
        "same_ordered_global_queue_across_settings": all(
            pq.read_table(args.output / f"round-{repeat}-baseline" / "review.parquet", columns=["id"]).equals(
                pq.read_table(args.output / f"round-{repeat}-calibrated" / "review.parquet", columns=["id"])
            )
            for repeat in range(args.repeats)
        ),
        "summary": summary,
        "runs": runs,
    }
    (args.output / "pawsx-contamination-calibration-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkout", "corpus", "output", "reference"):
        parser.add_argument(f"--{flag}", required=flag == "output", type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--score-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inputs", nargs="+", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ngram", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--threshold", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.score_worker:
        score_ray(args)
    elif args.checkout and args.corpus:
        benchmark(args)
    else:
        parser.error("--checkout and --corpus are required")


if __name__ == "__main__":
    main()
