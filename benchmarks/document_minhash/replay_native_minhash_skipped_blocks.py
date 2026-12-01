"""Exercise native MinHash when Ray Data is permitted to skip a failed block."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_ray_bts_recipe import checksum, document_lines


def prepare(work, documents):
    source = work / "input"
    source.mkdir()
    expected = []
    input_digests = {}
    for group in ("drop", "keep"):
        rows = []
        for index in range(documents // 2):
            key = f"{group}-{index}"
            text = group + hashlib.shake_256(key.encode()).hexdigest(48)
            payload = hashlib.shake_256(f"payload-{key}".encode()).hexdigest(96)
            rows.append({"id": key, "text": text, "payload": payload})
        expected.extend(rows)
        path = source / f"{group}.parquet"
        pq.write_table(pa.Table.from_pylist([row for row in rows for _ in range(4)]), path)
        input_digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return source, sorted(document_lines(expected)), input_digests


def main(args):
    sys.path.insert(0, str(Path.cwd()))
    import ray

    from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as native

    args.output.mkdir(parents=True)
    source, oracle, source_digests = prepare(args.output, args.documents)
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        object_store_memory=256 << 20,
        include_dashboard=False,
        logging_level="ERROR",
    )
    try:
        ray.data.DataContext.get_current().max_errored_blocks = -1
        operator = native.RayBTSMinhashCppDeduplicator(
            work_dir=str(args.output),
            tokenization="character",
            window_size=6,
            num_permutations=32,
            num_bands=8,
            num_rows_per_band=4,
            union_find_parallel_num=2,
        )
        checkpoint_root = args.output / ".tmp" / ray.get_runtime_context().get_job_id()

        def export(name):
            destination = args.output / name
            start = perf_counter()
            filtered = operator.run(ray.data.read_parquet(source.as_posix()))
            assert filtered.context.max_errored_blocks == -1
            filtered.write_parquet(destination.as_posix())
            seconds = perf_counter() - start
            output = sorted(document_lines(pq.read_table(destination).to_pylist()))
            return output, {"seconds": seconds, "rows": len(output), "sha256": checksum(output)}

        class SkipHashBlock(native.MinhashCalculator):
            def calc_minhash(self, text_list, uids, thread_num=4):
                if any(text.as_py().startswith("drop") for text in text_list):
                    raise RuntimeError("Injected failure before sending native MinHash bands")
                return super().calc_minhash(text_list, uids, thread_num)

        class SkipFilterBlock(native.MinhashFilter):
            def __call__(self, samples):
                if any(text.as_py().startswith("drop") for text in samples["text"]):
                    raise RuntimeError("Injected failure while filtering native MinHash rows")
                return super().__call__(samples)

        if args.stage == "filter":
            target_name, faulty_operator = "MinhashFilter", SkipFilterBlock
        else:
            target_name, faulty_operator = "MinhashCalculator", SkipHashBlock

        complete, normal = export("normal")
        assert complete == oracle
        earlier_checkpoints = set(checkpoint_root.iterdir())
        with patch.object(native, target_name, faulty_operator):
            try:
                actual, failed = export("fault")
            except Exception as error:
                failed = {"export_published": (args.output / "fault").exists()}
                if args.stage == "filter":
                    if "Injected failure while filtering native MinHash rows" not in str(error):
                        raise
                    failed["filter_error_propagated"] = True
                else:
                    match = re.fullmatch(r"Native MinHash hashed (\d+) of (\d+) committed rows", str(error))
                    if not match:
                        raise
                    failed["hashed_rows"] = int(match[1])
                    failed["committed_rows"] = int(match[2])
                    assert failed["hashed_rows"] == args.documents * 2
                    assert failed["committed_rows"] == args.documents * 4
                assert not failed["export_published"]
                assert args.expect == "reject"
            else:
                assert actual != oracle
                failed["matches_oracle"] = False
                failed["export_published"] = True
                assert args.expect == "incomplete"
        current_checkpoints = set(checkpoint_root.iterdir())
        assert earlier_checkpoints <= current_checkpoints
        stale = current_checkpoints - earlier_checkpoints
        failed["new_checkpoint_dirs"] = len(stale)
        failed["new_checkpoint_bytes"] = sum(path.stat().st_size for root in stale for path in root.rglob("*.parquet"))
        assert failed["new_checkpoint_dirs"] == int(args.expect == "incomplete")
        recovered, recovery = export("recovery")
        assert recovered == oracle
        report = {
            "ray": ray.__version__,
            "fault_stage": args.stage,
            "input_rows": args.documents * 4,
            "input_files": source_digests,
            "normal": normal,
            "fault": failed,
            "recovery": recovery,
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--expect", choices=("incomplete", "reject"), required=True)
    parser.add_argument("--stage", choices=("hash", "filter"), default="hash")
    parser.add_argument("--documents", type=int, default=2048)
    args = parser.parse_args()
    if args.documents < 2 or args.documents % 2:
        parser.error("--documents must be a positive even number")
    main(args)
