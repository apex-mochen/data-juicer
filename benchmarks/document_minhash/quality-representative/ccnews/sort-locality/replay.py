"""Run both MinHash representative policies through a complete Data-Juicer recipe."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter
from urllib.parse import urlsplit

import psutil
import pyarrow as pa
import pyarrow.parquet as pq


def run(root, work, source, policy, score_key, workers):
    work.mkdir(parents=True)
    out = work / "output.parquet"
    settings = {
        "num_permutations": 256,
        "num_bands": 32,
        "num_rows_per_band": 8,
        "window_size": 5,
    }
    if policy == "quality":
        settings["representative_score_key"] = score_key
    operations = []
    if policy == "presort":
        operations.append({"topk_specified_field_selector": {"field_key": score_key, "top_ratio": 1.0}})
    operations.append({"document_minhash_deduplicator": settings})
    params = {
        "project_name": "minhash-representative-policy",
        "dataset": {"configs": [{"type": "local", "path": source.as_posix()}]},
        "export_path": out.as_posix(),
        "export_type": "parquet",
        "np": workers,
        "use_cache": False,
        "open_tracer": False,
        "work_dir": (work / "op").as_posix(),
        "process": operations,
    }
    config = work / "recipe.json"
    config.write_text(json.dumps(params, indent=2), encoding="utf-8")
    with (work / "driver.log").open("wb") as logs:
        start = perf_counter()
        cmd = [sys.executable, "tools/process_data.py", "--config", str(config)]
        with subprocess.Popen(cmd, cwd=root, stdout=logs, stderr=subprocess.STDOUT) as recipe:
            root_process = psutil.Process(recipe.pid)
            stop = Event()
            peak = [0]

            def sample_rss():
                while not stop.is_set():
                    rss = 0
                    try:
                        children = root_process.children(recursive=True)
                    except psutil.NoSuchProcess:
                        return
                    for process in [root_process, *children]:
                        try:
                            rss += process.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    peak[0] = max(peak[0], rss)
                    stop.wait(0.05)

            sampler = Thread(target=sample_rss)
            sampler.start()
            try:
                status = recipe.wait()
            finally:
                stop.set()
                sampler.join()
            if status:
                raise subprocess.CalledProcessError(status, cmd)
        seconds = perf_counter() - start
    rows = pq.read_table(out).to_pylist()
    with out.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    log_text = (work / "driver.log").read_text(encoding="utf-8", errors="replace")
    stages = dict(re.findall(r"OP \[([^\]]+)\] Done in ([0-9.]+)s", log_text))
    assert "document_minhash_deduplicator" in stages
    return rows, {
        "seconds": seconds,
        "sha256": digest,
        "peak_child_tree_rss_bytes": peak[0],
        "operator_seconds": {op: float(t) for op, t in stages.items()},
    }


def summarize(rows):
    hosts = {}
    for row in rows:
        name = urlsplit(row["url"]).hostname
        hosts[name] = hosts.get(name, 0) + 1
    return {
        "documents": len(rows),
        "source_word_count": sum(row["token_count"] for row in rows),
        "mean_nonrepeated_five_gram_fraction": mean(row["score"] for row in rows),
        "unique_hosts": len(hosts),
        "host_entropy_bits": -sum((n / len(rows)) * math.log2(n / len(rows)) for n in hosts.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--score-key", default="score")
    parser.add_argument("--include-presort", action="store_true")
    parser.add_argument("--include-materialized", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    source = output / "input.parquet"
    table = pa.concat_tables([pq.read_table(path) for path in args.source])
    table = table.append_column("row_number", pa.array(range(len(table)), type=pa.int64()))
    table = table.append_column("quality", pa.StructArray.from_arrays([table["score"].combine_chunks()], ["nonrepeat"]))
    pq.write_table(table, source)
    original = table.to_pylist()
    expected_order = {row["row_number"]: row for row in original}
    expected_sorted = sorted(expected_order, key=lambda i: (-expected_order[i]["score"], i))
    sorted_path = output / "physical-score-order.parquet"
    pq.write_table(table.take(expected_sorted), sorted_path)
    policies = ("baseline", "quality", "presort") if args.include_presort else ("baseline", "quality")
    if args.include_materialized:
        policies = (*policies, "materialized")
    by_policy = {policy: [] for policy in policies}
    retained = {}
    for n in range(1, args.pairs + 1):
        offset = (n - 1) % len(policies)
        arms = policies[offset:] + policies[:offset]
        for policy in arms:
            rows, result = run(
                args.checkout.resolve(),
                output / f"{n}-{policy}",
                sorted_path if policy == "materialized" else source,
                policy,
                args.score_key,
                args.workers,
            )
            numbers = [row["row_number"] for row in rows]
            assert len(numbers) == len(set(numbers))
            if policy not in {"presort", "materialized"}:
                assert numbers == sorted(numbers)
            else:
                assert numbers == sorted(numbers, key=lambda i: (-expected_order[i]["score"], i))
            assert all(
                {key: row[key] for key in expected_order[i]} == expected_order[i] for row, i in zip(rows, numbers)
            )
            if policy in retained:
                assert retained[policy] == numbers
            retained[policy] = numbers
            by_policy[policy].append(result)
            print(n, policy, len(rows), result["seconds"], flush=True)
    assert len(retained["baseline"]) == len(retained["quality"])
    if "presort" in retained:
        assert set(retained["presort"]) == set(retained["quality"])
    if "materialized" in retained:
        assert retained["materialized"] == retained["presort"]
    different = set(retained["quality"]) - set(retained["baseline"])
    scores = {key: summarize([expected_order[i] for i in ids]) for key, ids in retained.items()}
    metrics = {
        "input_rows": len(table),
        "workers": args.workers,
        "score_key": args.score_key,
        "source_shards_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.source},
        "changed_representatives": len(different),
        "presort_order_matches_quality": retained["presort"] == retained["quality"] if "presort" in retained else None,
        "summary": scores,
        "runs": by_policy,
        "median_peak_child_tree_rss_mib": {
            key: median(r["peak_child_tree_rss_bytes"] for r in runs) / (1 << 20) for key, runs in by_policy.items()
        },
        "median_rows_per_second": {
            key: len(table) / median(r["seconds"] for r in runs) for key, runs in by_policy.items()
        },
        "selected_row_numbers": retained,
    }
    (output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "selected_row_numbers"}))


if __name__ == "__main__":
    main()
