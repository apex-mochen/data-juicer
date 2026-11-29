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
from time import perf_counter, process_time, sleep

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_multilingual import digest


SPILL_STATS_MARKER = "Ray object-store counters = "
CPU_BATCH_MARKER = "Ray CPU batch = "
MERGE_MARKER = "Ray merge barriers = "
SESSION_MARKER = "Ray session phases = "
PLACEMENT_MARKER = "Ray merge actor placement = "
FILTER_MARKER = "Ray filter consumption detail = "


def report_cpu_batch(stage, rows, wall_started, cpu_started, *, capture_start=False, memory=None):
    measurement = {
        "stage": stage,
        "rows": rows,
        "wall_seconds": perf_counter() - wall_started,
        "cpu_seconds": process_time() - cpu_started,
    }
    if capture_start:
        measurement["started"] = wall_started
    if memory is not None:
        measurement["worker_memory"] = memory
    print(f"{CPU_BATCH_MARKER}{json.dumps(measurement)}", flush=True)


def store_counters(context):
    from ray._private.internal_api import get_memory_info_reply, get_state_from_address

    started = perf_counter()
    state = get_state_from_address(context.address_info["gcs_address"])
    stats = get_memory_info_reply(state).store_stats
    return {
        "spilled_bytes": stats.spilled_bytes_total,
        "restored_bytes": stats.restored_bytes_total,
        "spilled_objects": stats.spilled_objects_total,
        "restored_objects": stats.restored_objects_total,
        "sample_seconds": perf_counter() - started,
    }


def filter_iteration_stats(result):
    current = result._current_executor
    summary = current.get_stats().to_summary() if current else result._get_stats_summary()
    stats = summary.iter_stats
    timers = (
        "initialize_time",
        "time_to_first_batch",
        "block_time",
        "get_ref_bundles_time",
        "get_time",
        "format_time",
        "user_time",
        "total_time",
    )
    return {field: getattr(stats, field).get() for field in timers}


def actor_node_id(_actor):
    import ray

    return ray.get_runtime_context().get_node_id()


def worker(args):
    import ray

    from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
        RayBTSMinhashDeduplicatorWithUid,
    )

    placement_actors = {}

    class MergeProfileRayMinhash(RayBTSMinhashDeduplicatorWithUid):
        def merge(self):
            if args.local_nodes == 2:
                placement_actors.update(union_find=self.union_find_list, edge_buffer=self.remote_edge_buffers)
            if not args.profile_session:
                return super().merge()
            self.merge_barriers = []
            super().merge()
            durations = self.merge_barriers
            if len(durations) < 3 or len(durations) % 2 != 1:
                raise RuntimeError(f"Unexpected BTS merge barrier count: {len(durations)}")
            print(
                MERGE_MARKER
                + json.dumps(
                    {
                        "redistribute": durations[0],
                        "balance": durations[1:-1:2],
                        "exchange": durations[2:-1:2],
                        "squeeze": durations[-1],
                    }
                ),
                flush=True,
            )

        def merge_op_batch(self, object_refs):
            if not args.profile_session:
                return super().merge_op_batch(object_refs)
            started = perf_counter()
            result = super().merge_op_batch(object_refs)
            self.merge_barriers.append(perf_counter() - started)
            return result

    base_class = (
        MergeProfileRayMinhash if args.profile_session or args.local_nodes == 2 else RayBTSMinhashDeduplicatorWithUid
    )

    class TimedRayMinhash(base_class):
        def calc_minhash(self, text_list, uid_list):
            worker_process = psutil.Process() if args.profile_minhash_workers else None
            initial_memory = worker_process.memory_info() if worker_process else None
            wall_started = perf_counter()
            cpu_started = process_time()
            result = super().calc_minhash(text_list, uid_list)
            memory = None
            if worker_process:
                observed = worker_process.memory_info()
                memory = {
                    "pid": worker_process.pid,
                    "rss_before": initial_memory.rss,
                    "rss_after": observed.rss,
                    "peak_working_set": observed.peak_wset,
                }
            report_cpu_batch(
                "minhash",
                len(text_list),
                wall_started,
                cpu_started,
                capture_start=args.profile_minhash_workers,
                memory=memory,
            )
            return result

        def filter_with_union_find(self, samples):
            wall_started = perf_counter()
            cpu_started = process_time()
            result = super().filter_with_union_find(samples)
            report_cpu_batch(
                "filter", len(samples), wall_started, cpu_started, capture_start=args.profile_filter_consumption
            )
            return result

    session_started = perf_counter()
    cluster = None
    try:
        if args.local_nodes == 2:
            from ray.cluster_utils import Cluster

            if sys.platform == "win32":
                os.environ["RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER"] = "1"
            cluster = Cluster()
            for _ in range(2):
                cluster.add_node(
                    num_cpus=2,
                    object_store_memory=args.object_store_mib << 19,
                    node_ip_address="127.0.0.1",
                    include_dashboard=False,
                )
            context = ray.init(address=cluster.address, logging_level="ERROR")
        else:
            context = ray.init(
                address="local",
                num_cpus=4,
                include_dashboard=False,
                object_store_memory=args.object_store_mib << 20,
                logging_level="ERROR",
            )
        cluster_ready = perf_counter()
        ray.data.DataContext.get_current().execution_options.preserve_order = True
        operator_class = TimedRayMinhash if args.profile_cpu_batches else base_class
        bands, rows_per_band = args.band_layout or (None, None)
        operator = operator_class(
            tokenization=args.tokenization,
            window_size=10,
            num_permutations=128 if bands is None else bands * rows_per_band,
            num_bands=bands,
            num_rows_per_band=rows_per_band,
            jaccard_threshold=0.7,
            union_find_parallel_num=args.union_find_actors,
            minhash_batch_size=256,
            work_dir=str(args.output.parent),
        )
        read_options = {} if args.read_blocks is None else {"override_num_blocks": args.read_blocks}
        source = ray.data.read_parquet(args.input.as_posix(), **read_options)
        if args.clean_html:
            from data_juicer.ops.mapper.clean_html_mapper import CleanHtmlMapper

            mapper = CleanHtmlMapper()

            def clean_html(batch):
                import selectolax.lexbor  # noqa: F401

                if args.profile_cpu_batches:
                    wall_started = perf_counter()
                    cpu_started = process_time()
                cleaned = mapper.process_batched({"text": batch["text"].to_pylist()})
                column = batch.schema.get_field_index("text")
                result = batch.set_column(column, "text", pa.array(cleaned["text"]))
                if args.profile_cpu_batches:
                    report_cpu_batch("clean_html", len(batch), wall_started, cpu_started)
                return result

            source = source.map_batches(clean_html, batch_format="pyarrow")
        input_ready = perf_counter()
        result = operator.run(source)
        result_ready = perf_counter()
        filter_store_before = store_counters(context) if args.profile_filter_consumption else None
        consume_started = perf_counter()
        rows = result.take_all()
        filtered = perf_counter()
        print(f"Filter consumption seconds = {filtered - consume_started}", flush=True)
        if args.profile_filter_consumption:
            filter_store_after = store_counters(context)
            stages = {
                "started": consume_started,
                "finished": filtered,
                "iteration": filter_iteration_stats(result),
                "object_store": {
                    field: filter_store_after[field] - filter_store_before[field]
                    for field in ("spilled_bytes", "restored_bytes", "spilled_objects", "restored_objects")
                },
                "measurement_seconds": filter_store_before["sample_seconds"] + filter_store_after["sample_seconds"],
            }
            print(FILTER_MARKER + json.dumps(stages), flush=True)
        export_started = perf_counter() if args.profile_filter_consumption else filtered
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=out)
        exported = perf_counter()
        if cluster is not None:
            placement = {}
            for role in ("union_find", "edge_buffer"):
                actors = placement_actors[role]
                placements = ray.get([actor.__ray_call__.remote(actor_node_id) for actor in actors], timeout=30)
                placement[role] = {node: placements.count(node) for node in sorted(set(placements))}
                if len(placement[role]) != 2:
                    raise RuntimeError(f"Expected {role} actors on both Ray nodes, got {placement[role]}")
            print(f"{PLACEMENT_MARKER}{json.dumps(placement)}", flush=True)
        if args.spill_stats:
            print(f"{SPILL_STATS_MARKER}{json.dumps(store_counters(context))}", flush=True)
        teardown_started = perf_counter()
    finally:
        ray.shutdown()
        if cluster is not None:
            cluster.shutdown()
    if args.profile_session:
        closed = perf_counter()
        phases = {
            "cluster_startup": cluster_ready - session_started,
            "operator_and_input_setup": input_ready - cluster_ready,
            "operator_run": result_ready - input_ready,
            "consume_filtered": filtered - consume_started,
            "export_jsonl": exported - export_started,
            "post_export": teardown_started - exported,
            "cluster_shutdown": closed - teardown_started,
        }
        if args.profile_filter_consumption:
            phases["observe_filter"] = (consume_started - result_ready) + (export_started - filtered)
        print(f"{SESSION_MARKER}{json.dumps(phases)}", flush=True)


def run(args, checkout, source, output):
    spill_stats = getattr(args, "spill_stats", False)
    profile_cpu_batches = getattr(args, "profile_cpu_batches", False)
    profile_session = getattr(args, "profile_session", False)
    profile_filter = getattr(args, "profile_filter_consumption", False)
    profile_minhash = getattr(args, "profile_minhash_workers", False)
    local_nodes = getattr(args, "local_nodes", 1)
    read_blocks = getattr(args, "read_blocks", None)
    band_layout = getattr(args, "band_layout", None)
    tokenization = getattr(args, "tokenization", "character")
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(path) for path in [checkout, *args.extra_pythonpath]),
        "PYTHONUTF8": "1",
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
        "--union-find-actors",
        str(getattr(args, "union_find_actors", 2)),
        "--local-nodes",
        str(local_nodes),
    ]
    if args.clean_html:
        argv.append("--clean-html")
    if spill_stats:
        argv.append("--spill-stats")
    if profile_cpu_batches:
        argv.append("--profile-cpu-batches")
    if profile_session:
        argv.append("--profile-session")
    if profile_filter:
        argv.append("--profile-filter-consumption")
    if profile_minhash:
        argv.append("--profile-minhash-workers")
    if read_blocks is not None:
        argv.extend(("--read-blocks", str(read_blocks)))
    if band_layout is not None:
        argv.extend(("--band-layout", *map(str, band_layout)))
    if tokenization != "character":
        argv.extend(("--tokenization", tokenization))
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
        "merge_seconds": float(read_measurement("merge time = ")),
        "filter_consumption_seconds": float(read_measurement("Filter consumption seconds = ")),
        "peak_rss_mib": peak / 2**20,
        "missed_samples": misses,
        "output": digest(output),
    }
    if spill_stats:
        measurement["object_store"] = json.loads(read_measurement(SPILL_STATS_MARKER))
    if profile_filter:
        measurement["filter_detail"] = json.loads(read_measurement(FILTER_MARKER))
    if profile_session:
        barriers = json.loads(read_measurement(MERGE_MARKER))
        phases = json.loads(read_measurement(SESSION_MARKER))
        phases["outside_worker_phases"] = elapsed - sum(phases.values())
        measurement["merge_barriers"] = barriers
        measurement["session_phases"] = phases
    if local_nodes == 2:
        measurement["actor_placement"] = json.loads(read_measurement(PLACEMENT_MARKER))
    if profile_cpu_batches:
        batch_samples = [
            json.loads(line.split(CPU_BATCH_MARKER, 1)[1]) for line in log.splitlines() if CPU_BATCH_MARKER in line
        ]
        if not batch_samples:
            raise RuntimeError(f"No CPU batch measurements. See {log_path}")
        measurement["cpu_batches"] = batch_samples
    return measurement


def main(args):
    source = pq.read_table(args.input)
    if args.prepared_uids:
        if "__dj__uid" not in source.column_names:
            raise ValueError("--prepared-uids requires a __dj__uid column")
        uids = source["__dj__uid"]
        if not pa.types.is_integer(uids.type) or uids.null_count:
            raise ValueError("--prepared-uids requires non-null integer UIDs")
        if len(set(uids.to_pylist())) != len(uids):
            raise ValueError("--prepared-uids requires unique UIDs")
    elif "__dj__uid" in source.column_names:
        raise ValueError("--input must be the source Parquet without a prepared __dj__uid column")
    args.output.mkdir(parents=True)
    if args.clean_html:
        words = re.compile(r"(\S+)")
        text = [
            "<article><p>" + words.sub(r"<span><em><b>\1</b></em></span>", escape(value)) + "</p></article>"
            for value in source["text"].to_pylist()
        ]
        source = source.set_column(source.schema.get_field_index("text"), "text", pa.array(text))
    if not args.prepared_uids:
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
        "tokenization": args.tokenization,
        "object_store_mib": args.object_store_mib,
        "union_find_actors": getattr(args, "union_find_actors", 2),
        "revisions": {
            arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            for arm, checkout in checkouts.items()
        },
        "runs": {arm: [] for arm in checkouts},
        "run_order": [],
    }
    if getattr(args, "read_blocks", None) is not None:
        report["read_blocks"] = args.read_blocks
    if args.band_layout is not None:
        report["band_layout"] = args.band_layout
    if getattr(args, "profile_session", False):
        report["profile_session"] = True
    if args.profile_filter_consumption:
        report["profile_filter_consumption"] = True
    if args.profile_minhash_workers:
        report["profile_minhash_workers"] = True
    if args.local_nodes == 2:
        report["local_nodes"] = args.local_nodes
    if args.prepared_uids:
        report["provided_uid_type"] = str(source["__dj__uid"].type)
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
            for key in ("seconds", "minhash_seconds", "merge_seconds", "filter_consumption_seconds", "peak_rss_mib")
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
    parser.add_argument("--union-find-actors", type=int, default=2)
    parser.add_argument("--local-nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prepared-uids", action="store_true", help="use the input Parquet integer UID column")
    parser.add_argument("--read-blocks", type=int, help="override the number of output blocks from the Parquet reader")
    parser.add_argument("--band-layout", type=int, nargs=2, metavar=("BANDS", "ROWS_PER_BAND"))
    parser.add_argument("--tokenization", choices=("character", "punctuation", "space"), default="character")
    parser.add_argument("--clean-html", action="store_true")
    parser.add_argument(
        "--spill-stats", action="store_true", help="sample Ray's cumulative object-store counters before shutdown"
    )
    parser.add_argument(
        "--profile-cpu-batches", action="store_true", help="time HTML cleaning, CPU hashing and duplicate filtering"
    )
    parser.add_argument("--profile-session", action="store_true", help="time Ray session phases and merge barriers")
    parser.add_argument(
        "--profile-filter-consumption", action="store_true", help="measure Ray iterator waits and filter-phase restores"
    )
    parser.add_argument(
        "--profile-minhash-workers",
        action="store_true",
        help="record MinHash task start times and Windows worker peak working sets",
    )
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--variant", nargs=2, action="append", default=[], metavar=("NAME", "CHECKOUT"))
    parser.add_argument("--expected-export", type=Path)
    parser.add_argument("--worker", action="store_true")
    options = parser.parse_args()
    if options.profile_filter_consumption or options.profile_minhash_workers:
        options.profile_cpu_batches = True
    if options.profile_minhash_workers and sys.platform != "win32":
        parser.error("--profile-minhash-workers requires Windows peak working set metrics")
    if options.band_layout is not None and min(options.band_layout) < 1:
        parser.error("band layout entries must be positive")
    required = ("input", "output") if options.worker else ("input", "output", "before", "after")
    if any(getattr(options, name) is None for name in required):
        parser.error("provide " + ", ".join(f"--{name}" for name in required))
    if options.pairs < 1 or options.union_find_actors < 1:
        parser.error("--pairs and --union-find-actors must be positive")
    if options.read_blocks is not None and options.read_blocks < 1:
        parser.error("--read-blocks must be positive")
    variant_names = [name for name, _ in options.variant]
    if any(not re.fullmatch(r"[a-z][a-z0-9-]*", name) for name in variant_names):
        parser.error("variant names must use lowercase letters, numbers, or hyphens, starting with a letter")
    if len(set(variant_names + ["before", "after"])) != len(variant_names) + 2:
        parser.error("variant names must be unique and distinct from before and after")
    worker(options) if options.worker else main(options)
