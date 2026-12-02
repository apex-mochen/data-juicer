import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

OP = "data_juicer/ops/deduplicator/ray_bts_minhash_cpp_deduplicator.py"

p = argparse.ArgumentParser()
p.add_argument("before", type=Path)
p.add_argument("after", type=Path)
p.add_argument("inputs", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--pairs", type=int, default=3)
args = p.parse_args()
before, after = args.before, args.after


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


setup = json.loads((args.before.parent / "setup.json").read_text(encoding="utf8"))
model = args.before.parent / "cc-news.model"
assert digest(model) == setup["model_sha256"]
for key, root in (("before", before), ("after", after)):
    assert digest(root / OP) == setup["operator_sha256"][key]
    for name, expected in setup["binary_sha256"].items():
        assert digest(root / Path(OP).parent / name) == expected

out = args.out
out.mkdir()
replay = Path(__file__).resolve().parents[1] / "tokenizers" / "replay.py"
result = {
    "setup": setup,
    "fixture_sha256": {
        p.name: digest(p) for p in sorted(args.inputs.glob("*.parquet"))
    },
    "full": {},
    "isolated": {},
}
for tokenizer in ("sentencepiece",):
    for mode in ("isolated", "full"):
        runs = []
        pairs = 1 if mode == "isolated" else args.pairs
        for pair in range(1, pairs + 1):
            for arm in ("before", "after") if pair % 2 else ("after", "before"):
                tree = getattr(args, arm)
                tag = f"{mode}-{tokenizer}-{pair}-{arm}"
                work = out / tag
                env = os.environ | {
                    "PYTHONPATH": str(tree)
                    + os.pathsep
                    + os.environ.get("PYTHONPATH", "")
                }
                log = out / (tag + ".log")
                with log.open("wb") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            str(replay),
                            str(args.inputs),
                            str(work),
                            mode,
                            "long",
                            "--tokenizer",
                            tokenizer,
                            "--model",
                            str(model),
                        ],
                        cwd=tree,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                row = json.loads((work / "result.json").read_text(encoding="utf-8"))
                if mode == "full":
                    actor_stats = [
                        json.loads(entry)
                        for entry in re.findall(
                            r"MINHASH_ACTOR_METRIC (\{[^\n\r]+\})",
                            log.read_text(encoding="utf-8", errors="replace"),
                        )
                    ]
                    assert len(actor_stats) == 2 and all(
                        x["rows"] == 128 for x in actor_stats
                    ), actor_stats
                    row["actors"] = actor_stats
                    row["peak_worker_bytes"] = max(
                        x["peak_worker_bytes"] for x in actor_stats
                    )
                    row["rows_per_second"] = row["input_rows"] / row["session_seconds"]
                    keys = ("retained", "rows_sha256", "ordered_sha256")
                else:
                    keys = ("bands", "sha256")
                if runs:
                    assert all(row[k] == runs[0][k] for k in keys), (tag, row)
                row.update(arm=arm, pair=pair)
                runs.append(row)
                print(tag, json.dumps(row), flush=True)
        fields = ["peak_worker_bytes"] + (
            ["rows_per_second", "session_seconds"] if mode == "full" else ["seconds"]
        )
        result[mode][tokenizer] = {
            "runs": runs,
            "median": {
                arm: {k: median(x[k] for x in runs if x["arm"] == arm) for k in fields}
                for arm in ("before", "after")
            },
        }
        (out / "results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
