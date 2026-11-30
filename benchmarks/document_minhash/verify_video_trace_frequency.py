"""Exercise exact video deduplication with real MP4 packets and complete traces."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_exact_document import stage_times
from benchmark_multilingual import digest, run


def render_clip(path, variant):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=12)
        stream.width = 96
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        frames = np.zeros((64, 96, 3), dtype=np.uint8)
        for index in range(12):
            frames[:, :, :] = 0
            frames[:, :, variant] = 48 + index * 8
            frames[16:48, index * 3 : index * 3 + 24, (variant + 1) % 3] = 240
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frames, format="rgb24")))
        container.mux(stream.encode())


def fixture(output):
    videos = [output / f"clip-{index}.mp4" for index in range(3)]
    for index, path in enumerate(videos):
        render_clip(path, index)
    examples = (
        (0, "Red"),
        (1, "Green"),
        (0, "Red"),
        (0, "Another caption"),
        (None, "Missing clip"),
        (1, "Green"),
        (2, "Blue"),
        (0, "Another caption"),
        (None, "Missing clip"),
        (2, "Blue"),
        (1, "Different caption"),
        (2, "Blue"),
    )
    table = pa.table(
        {
            "id": [f"row-{index:02d}" for index in range(len(examples))],
            "text": [text for _, text in examples],
            "videos": [[str(videos[clip])] if clip is not None else [] for clip, _ in examples],
        }
    )
    target = output / "input.parquet"
    pq.write_table(table, target)
    return target, len(table), {path.name: digest(path)["sha256"] for path in videos}


def main(args):
    args.output.mkdir(parents=True)
    os.environ["PYTHONHASHSEED"] = "0"
    source, rows, videos = fixture(args.output)
    checkouts = {"before": args.before, "after": args.after}
    results = {}
    for mode in ("video_only", "video_and_text"):
        runs = {}
        for side, checkout in checkouts.items():
            job = args.output / f"{mode}-{side}"
            result = run(
                checkout,
                source,
                job,
                2,
                rows,
                [args.pyav_path],
                operator="video_deduplicator",
                operator_args={"consider_text": mode == "video_and_text"},
                trace_num=319,
                cache_directory=job / "reader-cache",
                read_stage_times=stage_times,
            )
            with (job / "retained.jsonl").open(encoding="utf-8") as source_rows:
                result["retained_ids"] = [json.loads(line)["id"] for line in source_rows]
            runs[side] = result
        for key in ("retained", "trace", "retained_ids"):
            if runs["before"][key] != runs["after"][key]:
                raise ValueError(f"Video workflow outputs differed in {mode}, key {key}")
        if not runs["after"]["trace"]["lines"]:
            raise ValueError(f"No duplicate video traces in {mode}")
        results[mode] = runs
    report = {
        "rows": rows,
        "av_version": av.__version__,
        "video_sha256": videos,
        "revisions": {
            side: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
            for side, path in checkouts.items()
        },
        "modes": results,
    }
    (args.output / "video-traces.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "pyav-path"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
