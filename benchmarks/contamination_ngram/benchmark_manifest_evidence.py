"""Compare an atomic manifest-to-evidence review with the two-command workflow."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from benchmark_ngram_cli import measure_cli, sha256
from benchmark_reference_evidence import rank_evidence
from benchmark_review_suite_reservations import review

BUDGET = 319


def evidence_run(args, session, manifests, reference, cap):
    command = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--shard-manifest",
        *map(str, manifests),
        "--reference",
        str(reference),
        "--ngram-size",
        "13",
        "--threshold",
        "0.3",
        "--candidate-window",
        str(cap),
        "--budget",
        str(BUDGET),
        "--require-score-provenance",
        "--unique-id-key",
        "id",
        "--payload-column",
        "id",
        "--payload-column",
        "text",
        "--output",
        str(session / "unified.parquet"),
    ]
    metrics = measure_cli(
        command, args.checkout, {**os.environ, "PYTHONPATH": str(args.checkout)}, session / "unified.log"
    )
    return metrics, pq.read_table(session / "unified.parquet")


def compare(args, name, manifests, reference, cap, oracle):
    from benchmark_reference_evidence import localize

    root = args.output / name
    root.mkdir()
    full_order = rank_evidence(pq.read_table(oracle), BUDGET)
    rounds = []
    proof_windows = set()
    for trial in range(args.repeats):
        session = root / f"pair-{trial}"
        session.mkdir()
        record = {}
        tables = {}
        for mode in ("separate", "unified") if trial % 2 == 0 else ("unified", "separate"):
            if mode == "unified":
                timing, table = evidence_run(args, session, manifests, reference, cap)
                record[mode] = timing
            else:
                shortlist, rows = review(
                    args.checkout,
                    session,
                    "shortlist",
                    manifests,
                    cap + 1,
                    {},
                    unique_id_key="id",
                    payload_columns=["id", "text"],
                    use_manifests=True,
                )
                assert len(rows) == cap + 1
                evidence, table = localize(
                    args.checkout,
                    session,
                    "evidence",
                    session / "shortlist.parquet",
                    reference,
                    certify_tail=True,
                )
                record[mode] = {
                    "shortlist": shortlist,
                    "evidence": evidence,
                    "seconds": shortlist["seconds"] + evidence["seconds"],
                    "peak_process_tree_rss_mib": max(
                        shortlist["peak_process_tree_rss_mib"], evidence["peak_process_tree_rss_mib"]
                    ),
                }
            assert table["id"].to_pylist() == full_order
            proof = json.loads(table.schema.metadata[b"reference_evidence"])
            assert proof["certified_against_tail"]
            proof_windows.add(proof["certified_candidate_window"])
            tables[mode] = table
        assert tables["separate"].equals(tables["unified"], check_metadata=True)
        rounds.append(record)
    assert len(proof_windows) == 1
    summary = {
        name: {
            "median_seconds": median(trial[name]["seconds"] for trial in rounds),
            "worst_seconds": max(trial[name]["seconds"] for trial in rounds),
            "max_peak_rss_mib": max(trial[name]["peak_process_tree_rss_mib"] for trial in rounds),
        }
        for name in ("separate", "unified")
    }
    return {
        "source_manifest_sha256": [sha256(path) for path in manifests],
        "reference_sha256": sha256(reference),
        "full_rank_oracle_sha256": sha256(oracle),
        "ceiling": cap,
        "certified_prefix": proof_windows.pop(),
        "same_order_and_evidence_as_separate": True,
        "same_order_as_full_oracle": True,
        "summary": summary,
        "runs": rounds,
    }


def run(args):
    args.output.mkdir(parents=True)
    paws_manifests = [args.paws_run / "round-0-baseline" / f"job-{i}.parquet" / "manifest.json" for i in range(4)]
    paws = compare(
        args,
        "pawsx",
        paws_manifests,
        args.paws_run / "reference.jsonl",
        638,
        args.previous_run / "pawsx/all-evidence.parquet",
    )
    mixed = compare(
        args,
        "mixed",
        [args.mixed_manifest],
        args.mixed_reference,
        2552,
        args.previous_run / "mixed/all-evidence.parquet",
    )

    # Replay the smaller, insufficient window and verify the prior output survives.
    failure = args.output / "small-window"
    failure.mkdir()
    stored = failure / "unified.parquet"
    shutil.copyfile(args.output / "mixed/pair-0/unified.parquet", stored)
    previous = sha256(stored)
    try:
        evidence_run(args, failure, [args.mixed_manifest], args.mixed_reference, 638)
    except RuntimeError:
        log = (failure / "unified.log").read_text(encoding="utf-8")
        if "the pooled boundary can outrank the reranked queue" not in log:
            raise
    else:
        raise AssertionError("an insufficient candidate window was accepted")
    assert sha256(stored) == previous
    report = {
        "integration_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
        ).strip(),
        "budget": BUDGET,
        "pawsx": paws,
        "mixed_35189": mixed,
        "failed_window_preserved_previous_output": True,
    }
    (args.output / "manifest-evidence-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("pawsx", "mixed_35189"):
        print(name, report[name]["certified_prefix"], json.dumps(report[name]["summary"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkout", "paws-run", "mixed-manifest", "mixed-reference", "previous-run", "output"):
        parser.add_argument(f"--{flag}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
