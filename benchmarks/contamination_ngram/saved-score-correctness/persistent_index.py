"""Replay ranked review of saved float32 contamination scores on Data-Juicer #1279.

Rebuild the 97,032-row mixed Parquet input as described in the contamination_ngram
README, "Reproduce the input". --corpus splits it into 35,189 queries and
61,843 references and inserts the original 319 exact copies using seed 431.
Alternatively, supply the existing --scored double-ratio Parquet and --reference.
Use fresh output directories. The reported timings use two workers and
--cpu-only, which skips model cleanup and disables optional package installation.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

STATS = "__dj__stats__"
RATIO = "contamination_ratio"
COUNT = "contamination_ngram_count"
BUDGET = 319


def main(args):
    for parent in Path(__file__).resolve().parents:
        if (parent / "benchmark_ngram_cli.py").is_file():
            sys.path.insert(0, str(parent))
            break
    import benchmark_ngram_cli as runner

    root = args.output.resolve()
    root.mkdir(parents=True)
    base, head = args.before.resolve(), args.after.resolve()
    if args.cpu_only:
        measure = runner.measure_cli

        def measure_cpu_cli(command, checkout, env, log):
            wrapper = [sys.executable, str(Path(__file__).resolve()), "--cpu-cli", command[-1]]
            return measure(wrapper, checkout, env, log)

        runner.measure_cli = measure_cpu_cli

    if args.corpus:
        source, reference, _, _ = runner.prepare(args.corpus, root, 35189, BUDGET)
        runner.run(base, root, "prepare-scores", source, reference, root / "prepare-index", [], 2,
                   scored_parquet=True, hash_outputs=False)
        original = root / "prepare-scores" / "scored.parquet"
    else:
        original, reference = args.scored.resolve(), args.reference.resolve()

    table = pq.read_table(original).replace_schema_metadata(None)
    pos = table.schema.get_field_index(STATS)
    score_type = pa.struct([(COUNT, pa.int64()), (RATIO, pa.float32())])
    source = root / "scored-float32.parquet"
    table = table.set_column(pos, STATS, table[STATS].cast(score_type))
    pq.write_table(table, source)
    rows = table.to_pylist()
    kept = [row for row in rows if row[STATS][RATIO] <= runner.THRESHOLD]
    expected_export = [{key: val for key, val in row.items() if key != STATS} for row in kept]
    queue = sorted((row for row in rows if row[STATS][RATIO] > runner.THRESHOLD),
                   key=lambda row: (-row[STATS][RATIO], -row[STATS][COUNT]))[:BUDGET]
    result = {"source_scored_double_sha256": runner.sha256(original), "source_scored_float32_sha256": runner.sha256(source),
              "reference_sha256": runner.sha256(reference), "input_rows": len(rows), "expected_retained": len(kept),
              "runs": {}}
    index_snapshot = None
    for name, checkout, ranked, cache in (
        ("baseline-ranked", base, True, root / "baseline-index"),
        ("baseline-untraced", base, False, root / "baseline-index"),
        ("candidate-ranked-cold", head, True, root / "index"),
        ("candidate-ranked-warm", head, True, root / "index"),
    ):
        job = root / name
        try:
            metrics, retained_ids = runner.run(
                checkout, root, name, source, reference, cache, [], 2, trace_num=BUDGET if ranked else None,
                trace_order="highest_overlap" if ranked else None, scored_parquet=True,
            )
        except RuntimeError:
            log = (job / "cli.log").read_text(encoding="utf-8", errors="replace")
            if name != "baseline-ranked" or "requires columnar contamination scores" not in log:
                raise
            result["runs"][name] = {"error": "requires columnar contamination scores"}
            continue
        assert name != "baseline-ranked", "expected the pre-fix revision to reject ranking"
        assert retained_ids == [row["id"] for row in kept]
        scored = pq.read_table(job / "scored.parquet")
        assert scored.schema.field(STATS).type == score_type and scored.to_pylist() == rows
        assert pq.read_table(job / "retained.parquet").to_pylist() == expected_export
        if ranked:
            trace = job / "trace" / f"sample_trace-{runner.OP}.jsonl"
            assert runner.read_jsonl(trace) == queue
            metrics["ranked_queue_sha256"] = runner.sha256(trace)
            snapshot = {p.name: (p.stat().st_mtime_ns, runner.sha256(p)) for p in cache.glob("*.bin")}
            assert len(snapshot) == 1 and (index_snapshot is None or snapshot == index_snapshot)
            index_snapshot = snapshot
        metrics.update(input_rows_per_second=len(rows) / metrics["seconds"], retained=len(kept))
        result["runs"][name] = metrics
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cpu-cli"]:
        from data_juicer.ops import base_op
        from data_juicer.utils.lazy_loader import LazyLoader

        def disable_install(*args, **kwargs):
            raise RuntimeError("Replay uses installed CPU dependencies")

        base_op.free_models = lambda: None
        LazyLoader._install_package = disable_install
        sys.argv = ["tools/process_data.py", "--config", sys.argv[2]]
        runpy.run_path("tools/process_data.py", run_name="__main__")
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--before", type=Path, required=True)
        parser.add_argument("--after", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--corpus", type=Path)
        group.add_argument("--scored", type=Path)
        parser.add_argument("--reference", type=Path)
        parser.add_argument("--cpu-only", action="store_true")
        args = parser.parse_args()
        if bool(args.scored) != bool(args.reference):
            parser.error("--scored and --reference must be supplied together")
        main(args)
