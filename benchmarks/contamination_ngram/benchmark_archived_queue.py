"""Compare a typed import and direct review of archived Arrow JSON Parquet scores."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"
BREAKDOWN = "contamination_breakdown"
SUITE = "suite_0"
THRESHOLD = 0.3
BUDGET = 319
RESERVE = 64
BATCH_SIZE = 2048


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def revision(checkout):
    return subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()


def rewrite_scores(path, output, *, encode):
    """Convert only the score storage type and keep the original payload columns."""
    with pq.ParquetFile(path) as source:
        writer = None
        try:
            for batch in source.iter_batches(batch_size=BATCH_SIZE):
                column = batch.schema.get_field_index(STATS)
                values = batch.column(column).to_pylist()
                if encode:
                    scores = pa.array(
                        [json.dumps(value, ensure_ascii=False, separators=(",", ":")) for value in values],
                        type=pa.json_(),
                    )
                else:
                    scores = pa.array([json.loads(value) for value in values])
                batch = batch.set_column(column, STATS, scores).replace_schema_metadata(None)
                if writer is None:
                    writer = pq.ParquetWriter(output, batch.schema)
                writer.write_batch(batch)
        finally:
            if writer is not None:
                writer.close()
    if writer is None:
        raise ValueError(f"Expected a nonempty scored shard: {path}")


def run_pipeline(args):
    from tools.postprocess.contamination_review import build_review_queue, write_shard_manifest

    paths = sorted(args.archive.glob("*.parquet"))
    if args.mode == "rewrite":
        normalized = []
        for path in paths:
            target = args.output / path.name
            rewrite_scores(path, target, encode=False)
            normalized.append(target)
        paths = normalized
    manifest = args.output / "scored.json"
    write_shard_manifest(paths, manifest)
    build_review_queue(
        None,
        args.output / "queue.parquet",
        budget=BUDGET,
        threshold=THRESHOLD,
        unique_id_key="id",
        suite_reservations={SUITE: RESERVE},
        require_score_provenance=True,
        shard_manifest=manifest,
    )


def logical_rows(paths):
    rows = []
    for path in paths:
        table = pq.read_table(path)
        decoded = table.to_pylist()
        if isinstance(table[STATS].type, pa.JsonType):
            for row in decoded:
                row[STATS] = json.loads(row[STATS])
        rows.extend(decoded)
    return rows


def score_priority(row):
    score = row[STATS]
    ratio = score[RATIO]
    return -math.inf if math.isnan(ratio) else ratio, score.get(COUNT) or 0


def suite_priority(row):
    score = row[STATS][BREAKDOWN]["suites"][SUITE]
    return score["ratio"], score["ngram_count"]


def oracle(rows):
    rejected = [row for row in rows if not row[STATS][RATIO] <= THRESHOLD]
    ranked = sorted(rejected, key=score_priority, reverse=True)
    eligible = sorted((row for row in rejected if suite_priority(row)[0] > THRESHOLD), key=suite_priority, reverse=True)
    selected = {row["id"] for row in eligible[:RESERVE]}
    for row in ranked:
        if len(selected) == BUDGET:
            break
        selected.add(row["id"])
    return [row for row in ranked if row["id"] in selected]


def run_checkout(checkout, target, *arguments):
    env = dict(os.environ, PYTHONPATH=str(checkout.resolve()))
    command = [sys.executable, str(Path(__file__).resolve()), *map(str, arguments)]
    subprocess.run(command, env=env, check=True, cwd=target)


def compare(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    sources = [path.resolve() for path in args.shards]
    if len(set(sources)) != len(sources):
        raise ValueError("Pass each source shard once, in its original order")
    archive = output / "archive"
    archive.mkdir()
    archive_paths = []
    for index, source in enumerate(sources):
        target = archive / f"scores-{index:02d}.parquet"
        rewrite_scores(source, target, encode=True)
        archive_paths.append(target)
    rows = logical_rows(archive_paths)
    assert rows == logical_rows(sources)
    assert len({row["id"] for row in rows}) == len(rows)
    expected = oracle(rows)
    assert len(expected) == BUDGET
    raw_scores = {}
    for path in archive_paths:
        table = pq.read_table(path, columns=["id", STATS])
        raw_scores.update(zip(table["id"].to_pylist(), table[STATS].to_pylist(), strict=True))
    summary = {
        "revisions": {"rewrite": revision(args.baseline), "native": revision(args.candidate)},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": {"datasets": version("datasets"), "pyarrow": pa.__version__},
        "rows": len(rows),
        "threshold": THRESHOLD,
        "review_budget": BUDGET,
        "reserved": {SUITE: RESERVE},
        "pairs": args.pairs,
        "shard_sha256": [digest(path) for path in sources],
        "archive_sha256": [digest(path) for path in archive_paths],
        "ordered_queue_id_digest": hashlib.sha256(json.dumps([row["id"] for row in expected]).encode()).hexdigest(),
        "trials": [],
    }
    for index in range(args.pairs):
        order = ("rewrite", "native") if index % 2 == 0 else ("native", "rewrite")
        for mode in order:
            target = output / f"{index}-{mode}"
            target.mkdir()
            checkout = args.baseline if mode == "rewrite" else args.candidate
            start = time.perf_counter()
            run_checkout(checkout, target, mode, archive, target)
            duration = time.perf_counter() - start
            queue = target / "queue.parquet"
            assert logical_rows([queue]) == expected
            if mode == "native":
                selected = pq.read_table(queue, columns=["id", STATS])
                assert isinstance(selected[STATS].type, pa.JsonType)
                assert selected[STATS].to_pylist() == [raw_scores[record] for record in selected["id"].to_pylist()]
            trial = {
                "mode": mode,
                "seconds": duration,
                "rows_per_sec": len(rows) / duration,
                "intermediate_parquet_bytes": sum(path.stat().st_size for path in target.glob("scores-*.parquet")),
            }
            summary["trials"].append(trial)
            print(json.dumps(trial), flush=True)
    summary["median_rows_per_sec"] = {
        mode: statistics.median(trial["rows_per_sec"] for trial in summary["trials"] if trial["mode"] == mode)
        for mode in ("rewrite", "native")
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def produce_fixture(args):
    from unittest.mock import patch

    from datasets import Features, Json, Value

    from data_juicer.core.data import NestedDataset
    from data_juicer.core.exporter import Exporter
    from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

    first = "common benchmark memorization positive abcdefghijklmnopqrstuvwxyz"
    second = "second exam question memory qwertyuiopasdfghjklzxcvbnm"
    references = {"ref1": args.output / "ref1.txt", "ref2": args.output / "ref2.txt"}
    for path, text in zip(references.values(), (first, second), strict=True):
        path.write_text(text + "\n", encoding="utf-8")
    rows = [{"id": "match", "text": first}, {"id": "clean", "text": "flamingos collect algae along pink shores"}]
    prior_rows = [{**row, STATS: {"prior_operator": {"lang": "en", "confidence": 1}}} for row in rows]
    features = Features({"id": Value("string"), "text": Value("string"), STATS: Json()})
    saved = args.output / "saved"
    NestedDataset.from_list(prior_rows, features=features).save_to_disk(str(saved))
    inputs = {"fresh": NestedDataset.from_list(rows), "archived": NestedDataset.load_from_disk(str(saved))}
    for name, dataset in inputs.items():
        path = args.output / f"{name}.parquet"
        op = BenchmarkContaminationFilter(
            benchmark_suites={key: str(value) for key, value in references.items()},
            ngram_size=13,
            threshold=0.2,
            auto_op_parallelism=False,
            stats_export_path=str(path),
        )
        exporter = Exporter(str(args.output / "retained.parquet"), export_in_parallel=False)
        with patch("data_juicer.ops.base_op.free_models", new=lambda: None):
            result = op.run(dataset, exporter=exporter)
        assert list(result["id"]) == ["clean"]
    assert pa.types.is_struct(pq.read_schema(args.output / "fresh.parquet").field(STATS).type)
    assert isinstance(pq.read_schema(args.output / "archived.parquet").field(STATS).type, pa.JsonType)
    fresh, archived = logical_rows([args.output / "fresh.parquet"]), logical_rows([args.output / "archived.parquet"])
    for original, with_prior in zip(fresh, archived, strict=True):
        assert with_prior[STATS].pop("prior_operator") == {"lang": "en", "confidence": 1}
        assert original == with_prior


def review_fixture(args):
    from tools.postprocess.contamination_review import build_review_queue, write_shard_manifest

    options = {"budget": BUDGET, "threshold": 0.2}
    fresh = args.fixture / "fresh.parquet"
    archived = args.fixture / "archived.parquet"
    queue = args.output / "queue.parquet"
    assert build_review_queue([fresh], queue, **options) == 1
    assert pq.read_table(queue)["id"].to_pylist() == ["match"]
    if args.reader == "baseline":
        previous = queue.read_bytes()
        try:
            build_review_queue([archived], queue, **options)
        except ValueError as exc:
            if "struct in scored Parquet shards" not in str(exc):
                raise
        else:
            raise AssertionError("Expected the baseline to reject archived stats")
        assert queue.read_bytes() == previous
        return
    manifest = args.output / "shards.json"
    write_shard_manifest([archived], manifest)
    assert build_review_queue(None, queue, shard_manifest=manifest, **options) == 1
    selected = pq.read_table(queue)
    assert selected["id"].to_pylist() == ["match"]
    assert isinstance(selected[STATS].type, pa.JsonType)
    assert selected[STATS].to_pylist() == pq.read_table(archived)[STATS].to_pylist()[:1]


def producer_smoke(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    fixture = output / "fixture"
    fixture.mkdir()
    run_checkout(args.scorer, fixture, "produce-fixture", fixture)
    for reader, checkout in (("baseline", args.baseline), ("candidate", args.candidate)):
        target = output / reader
        target.mkdir()
        run_checkout(checkout, target, "review-fixture", fixture, target, reader)
    print("The producer exported both inputs. The baseline rejected the archived export. The candidate queued it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("rewrite", "native"):
        worker = commands.add_parser(mode)
        worker.add_argument("archive", type=Path)
        worker.add_argument("output", type=Path)
        worker.set_defaults(action=run_pipeline)
    experiment = commands.add_parser("compare")
    experiment.add_argument("baseline", type=Path)
    experiment.add_argument("candidate", type=Path)
    experiment.add_argument("output", type=Path)
    experiment.add_argument("shards", type=Path, nargs="+")
    experiment.add_argument("--pairs", type=int, default=4)
    experiment.set_defaults(action=compare)
    smoke = commands.add_parser("producer-smoke")
    for name in ("scorer", "baseline", "candidate", "output"):
        smoke.add_argument(name, type=Path)
    smoke.set_defaults(action=producer_smoke)
    producer = commands.add_parser("produce-fixture")
    producer.add_argument("output", type=Path)
    producer.set_defaults(action=produce_fixture)
    reader = commands.add_parser("review-fixture")
    reader.add_argument("fixture", type=Path)
    reader.add_argument("output", type=Path)
    reader.add_argument("reader", choices=("baseline", "candidate"))
    reader.set_defaults(action=review_fixture)
    args = parser.parse_args()
    if args.mode == "compare" and args.pairs < 1:
        parser.error("--pairs must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
