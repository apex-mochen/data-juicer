"""Compare Ray BTS CPU MinHash sessions with stable input UIDs."""

import argparse
import json
import os
import re
import subprocess
import sys
from html import escape
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest


SPILL_STATS_MARKER = "Ray object-store counters = "


def worker(args):
    import ray

    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        RayBTSMinhashDeduplicatorWithUid,
    )

    context = ray.init(
        address="local",
        num_cpus=4,
        include_dashboard=False,
        object_store_memory=args.object_store_mib << 20,
        logging_level="ERROR",
    )
    try:
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        operator = RayBTSMinhashDeduplicatorWithUid(
            tokenization="character",
            window_size=10,
            num_permutations=128,
            jaccard_threshold=0.7,
            union_find_parallel_num=2,
            minhash_batch_size=256,
            work_dir=str(args.output.parent),
        )
        source = ray.data.read_parquet(args.input.as_posix())
        if args.clean_html:
            from data_juicer.ops.mapper.clean_html_mapper import CleanHtmlMapper

            mapper = CleanHtmlMapper()

            def clean_html(batch):
                import selectolax.lexbor  # noqa: F401

                cleaned = mapper.process_batched({"text": batch["text"].to_pylist()})
                column = batch.schema.get_field_index("text")
                return batch.set_column(column, "text", pa.array(cleaned["text"]))

            source = source.map_batches(clean_html, batch_format="pyarrow")
        result = operator.run(source)
        started = perf_counter()
        rows = result.take_all()
        print(f"Filter consumption seconds = {perf_counter() - started}", flush=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=out)
        if args.spill_stats:
            from ray._private.internal_api import get_memory_info_reply, get_state_from_address

            started = perf_counter()
            state = get_state_from_address(context.address_info["gcs_address"])
            stats = get_memory_info_reply(state).store_stats
            counters = {
                "spilled_bytes": stats.spilled_bytes_total,
                "restored_bytes": stats.restored_bytes_total,
                "spilled_objects": stats.spilled_objects_total,
                "restored_objects": stats.restored_objects_total,
                "sample_seconds": perf_counter() - started,
            }
            print(f"{SPILL_STATS_MARKER}{json.dumps(counters)}", flush=True)
    finally:
        ray.shutdown()


def run(args, checkout, source, output):
    spill_stats = getattr(args, "spill_stats", False)
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "RAY_DEDUP_LOGS": "0",
        "RAY_TMPDIR": str(output.parent),
    }
    argv = [
        sys.executable,
        __file__,
        "--worker",
        "--input",
        str(source),
        "--output",
        str(output),
        "--object-store-mib",
        str(args.object_store_mib),
    ]
    if args.clean_html:
        argv.append("--clean-html")
    if spill_stats:
        argv.append("--spill-stats")
    log_path = output.with_suffix(".log")
    peak = 0
    misses = 0
    with log_path.open("wb") as stderr:
        started = perf_counter()
        child = subprocess.Popen(argv, env=env, cwd=checkout, stdout=stderr, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                samples = [process, *process.children(recursive=True)]
                total = 0
                for member in samples:
                    try:
                        total += member.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak = max(peak, total)
            except (psutil.Error, OSError):
                misses += 1
            sleep(0.05)
        elapsed = perf_counter() - started
        if child.returncode:
            raise RuntimeError(f"Ray worker failed. See {log_path}")
    log = log_path.read_text(encoding="utf-8", errors="replace")

    def read_measurement(marker):
        return next(line.split(marker, 1)[1] for line in log.splitlines() if marker in line)

    measurement = {
        "seconds": elapsed,
        "minhash_seconds": float(read_measurement("MinHash time = ")),
        "filter_consumption_seconds": float(read_measurement("Filter consumption seconds = ")),
        "peak_rss_mib": peak / 2**20,
        "missed_samples": misses,
        "output": digest(output),
    }
    if spill_stats:
        measurement["object_store"] = json.loads(read_measurement(SPILL_STATS_MARKER))
    return measurement


def main(args):
    args.output.mkdir(parents=True)
    source = pq.read_table(args.input)
    if args.clean_html:
        words = re.compile(r"(\S+)")
        text = [
            "<article><p>" + words.sub(r"<span><em><b>\1</b></em></span>", escape(value)) + "</p></article>"
            for value in source["text"].to_pylist()
        ]
        source = source.set_column(source.schema.get_field_index("text"), "text", pa.array(text))
    source = source.append_column("__dj__uid", pa.array(range(len(source)), type=pa.int64()))
    input_path = args.output / "input.parquet"
    pq.write_table(source, input_path, row_group_size=256)
    checkouts = {"before": args.before, **dict(args.variant), "after": args.after}
    checkouts = {name: Path(checkout).resolve() for name, checkout in checkouts.items()}
    report = {
        "input_rows": len(source),
        "source_sha256": digest(args.input)["sha256"],
        "prepared_sha256": digest(input_path)["sha256"],
        "clean_html": args.clean_html,
        "object_store_mib": args.object_store_mib,
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
        "run_order": [],
    }
    expected = digest(args.expected_export) if args.expected_export else None
    if expected is not None:
        report["expected_export"] = expected
    arms = list(checkouts)
    for pair in range(args.pairs):
        start = pair % len(arms)
        order = arms[start:] + arms[:start]
        report["run_order"].append(order)
        for arm in order:
            folder = args.output / f"arm-{pair}-{arm}"
            folder.mkdir()
            result = run(args, checkouts[arm], input_path, folder / "retained.jsonl")
            if expected is None:
                expected = result["output"]
            assert result["output"] == expected, (pair, arm)
            report["runs"][arm].append(result)
            print(pair, arm, json.dumps(result), flush=True)
    report["medians"] = {
        arm: {
            key: median(run[key] for run in runs)
            for key in ("seconds", "minhash_seconds", "filter_consumption_seconds", "peak_rss_mib")
        }
        for arm, runs in report["runs"].items()
    }
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "input", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--object-store-mib", type=int, default=256)
    parser.add_argument("--clean-html", action="store_true")
    parser.add_argument(
        "--spill-stats", action="store_true", help="sample Ray's cumulative object-store counters before shutdown"
    )
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--variant", nargs=2, action="append", default=[], metavar=("NAME", "CHECKOUT"))
    parser.add_argument("--expected-export", type=Path)
    parser.add_argument("--worker", action="store_true")
    options = parser.parse_args()
    required = ("input", "output") if options.worker else ("input", "output", "before", "after")
    if any(getattr(options, name) is None for name in required):
        parser.error("provide " + ", ".join(f"--{name}" for name in required))
    if options.pairs < 1:
        parser.error("--pairs must be positive")
    variant_names = [name for name, _ in options.variant]
    if any(not re.fullmatch(r"[a-z][a-z0-9-]*", name) for name in variant_names):
        parser.error("variant names must use lowercase letters, numbers, or hyphens, starting with a letter")
    if len(set(variant_names + ["before", "after"])) != len(variant_names) + 2:
        parser.error("variant names must be unique and distinct from before and after")
    worker(options) if options.worker else main(options)
