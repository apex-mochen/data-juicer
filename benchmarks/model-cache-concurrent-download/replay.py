import argparse
import functools
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MODEL_NAME = "lid.176.bin"
JOBS = 4


def worker(config):
    from data_juicer.tools.process_data import main
    from data_juicer.utils import model_utils

    model_utils.MODEL_LINKS = os.environ["BENCH_MODEL_URL"]
    model_utils.BACKUP_MODEL_LINKS = {}
    gate = Path(os.environ["BENCH_GATE"])
    check_model = model_utils.check_model

    @functools.wraps(check_model)
    def synchronized(name, force=False):
        if name == MODEL_NAME and not force:
            gate.touch()
            deadline = time.monotonic() + 60
            while len(list(gate.parent.glob("*.ready"))) < JOBS:
                if time.monotonic() > deadline:
                    raise TimeoutError("Other pipelines did not reach model lookup")
                time.sleep(0.01)
        return check_model(name, force=force)

    model_utils.check_model = synchronized
    sys.argv = ["dj-process", "--config", config]
    main()


def run(root, side, repeat, phase, repos, model, shared=None):
    run_dir = root / f"{side}-{repeat}-{phase}"
    run_dir.mkdir()
    shared = shared or run_dir / "models"
    shared.mkdir(exist_ok=True)
    payload = model.read_bytes()
    transfers = []
    requests = []

    class WeightMirror(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != f"/{MODEL_NAME}":
                self.send_error(404)
                return
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            transfers.append(len(payload))

    with ThreadingHTTPServer(("127.0.0.1", 0), WeightMirror) as server:
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        processes = []
        outputs = []
        started = time.perf_counter()
        for i in range(JOBS):
            job = run_dir / str(i)
            job.mkdir()
            shutil.copyfile(root / "input.jsonl", job / "input.jsonl")
            output = job / "output.jsonl"
            outputs.append(output)
            config = job / "config.yaml"
            config.write_text(
                f'dataset:\n  configs:\n    - path: "{(job / "input.jsonl").as_posix()}"\n      type: local\n'
                f'work_dir: "{(job / "work").as_posix()}"\n'
                f'export_path: "{output.as_posix()}"\nnp: 1\nuse_cache: false\nkeep_stats_in_res_ds: true\n'
                "auto_op_parallelism: false\n"
                "process:\n  - language_id_score_filter:\n      lang: en\n      min_score: 0.8\n      num_proc: 1\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.update(
                PYTHONPATH=os.pathsep.join(
                    [str(repos[side]), env.get("PYTHONPATH", "")]
                ),
                PYTHONUTF8="1",
                DATA_JUICER_MODELS_CACHE=str(shared),
                DATA_JUICER_EXTERNAL_MODELS_HOME="",
                HF_DATASETS_CACHE=str(job / "hf-cache"),
                DATA_JUICER_CACHE_HOME=str(job / "dj-cache"),
                BENCH_MODEL_URL=f"http://127.0.0.1:{server.server_port}/",
                BENCH_GATE=str(run_dir / f"{i}.ready"),
            )
            with (job / "console.log").open("w", encoding="utf-8") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, __file__, "worker", str(config)],
                        cwd=job,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        codes = [process.wait(timeout=75) for process in processes]
        elapsed = time.perf_counter() - started
        server.shutdown()
        serving.join()

    results = []
    for code, output in zip(codes, outputs):
        if code or not output.exists():
            results.append({"exit_code": code})
            continue
        data = output.read_bytes()
        results.append(
            {"sha256": hashlib.sha256(data).hexdigest(), "rows": len(data.splitlines())}
        )
    models = {p.name: p.stat().st_size for p in shared.glob("*.bin")}
    result = dict(
        side=side,
        repeat=repeat,
        phase=phase,
        seconds=elapsed,
        results=results,
        get_count=len(requests),
        model_bytes_sent=sum(transfers),
        models=models,
    )
    print(json.dumps(result), flush=True)
    return result


def main(root, rounds, repos, model, fixture_path):
    import pyarrow.parquet as parquet

    root.mkdir()
    source = parquet.ParquetFile(fixture_path)
    rows = next(
        source.iter_batches(batch_size=8192, columns=["text", "title"])
    ).to_pylist()
    with (root / "input.jsonl").open("w", encoding="utf-8") as fixture:
        for index, row in enumerate(rows):
            fixture.write(
                json.dumps(
                    {"id": index, "text": row["text"], "title": row["title"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    results = []
    for repeat in range(rounds):
        for side in ["main", "patch"] if repeat % 2 == 0 else ["patch", "main"]:
            results.append(run(root, side, repeat, "cold", repos, model))
            if repeat == 0:
                results.append(
                    run(
                        root,
                        side,
                        repeat,
                        "warm",
                        repos,
                        model,
                        root / f"{side}-{repeat}-cold" / "models",
                    )
                )
            (root / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
            # The cache is isolated to this experiment. Delete only completed model copies.
            for cache_file in (root / f"{side}-{repeat}-cold" / "models").glob("*.bin"):
                cache_file.unlink()
    assert all(
        "exit_code" not in item
        for result in results
        if result["side"] == "patch"
        for item in result["results"]
    )
    assert all(
        result["get_count"] >= JOBS
        for result in results
        if result["side"] == "main" and result["phase"] == "cold"
    ), results
    digests = {
        (item["sha256"], item["rows"])
        for result in results
        for item in result["results"]
        if "sha256" in item
    }
    assert len(digests) == 1, digests
    print(
        {
            side: statistics.median(
                r["seconds"]
                for r in results
                if r["side"] == side and r["phase"] == "cold"
            )
            for side in repos
        }
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--main", type=Path, required=True)
        parser.add_argument("--patch", type=Path, required=True)
        parser.add_argument(
            "--model", type=Path, required=True, help="Local FastText lid.176.bin"
        )
        parser.add_argument(
            "--input", type=Path, required=True, help="Input Parquet with a text column"
        )
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--pairs", type=int, default=3)
        args = parser.parse_args()
        repos = {"main": args.main.resolve(), "patch": args.patch.resolve()}
        main(
            args.out.resolve(),
            args.pairs,
            repos,
            args.model.resolve(),
            args.input.resolve(),
        )
