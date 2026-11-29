"""Measure best-reference evidence on labeled and large signed contamination shortlists."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
from benchmark_multisuite_review import COUNT, RATIO, STATS
from benchmark_ngram_cli import measure_cli, sha256
from benchmark_pawsx_calibration import BUDGET, metrics, prepare, read_pairs
from benchmark_review_suite_reservations import review

SIZE = 13
THRESHOLD = 0.3
WINDOWS = (BUDGET, 2 * BUDGET, 4 * BUDGET, 8 * BUDGET)


def localize(checkout, session, tag, candidates, reference, *, budget=BUDGET, certify_tail=False):
    output = session / f"{tag}.parquet"
    command = [
        sys.executable,
        "-m",
        "tools.postprocess.contamination_reference_evidence",
        "--candidates",
        str(candidates),
        "--reference",
        str(reference),
        "--output",
        str(output),
        "--ngram-size",
        str(SIZE),
    ]
    if budget is not None:
        command.extend(["--budget", str(budget)])
    if certify_tail:
        command.append("--certify-tail")
    result = measure_cli(command, checkout, {**os.environ, "PYTHONPATH": str(checkout)}, session / f"{tag}.log")
    return result, pq.read_table(output)


def rank_evidence(table, budget):
    evidence = table["reference_evidence"].to_pylist()
    ranked = sorted(
        range(len(evidence)),
        key=lambda i: (evidence[i]["overlap_ratio"], evidence[i]["matching_ngram_count"]),
        reverse=True,
    )[:budget]
    return [table["id"][i].as_py() for i in ranked]


def certify_queue(args, output, manifests, reference, window, full_order):
    attempts = []
    while True:
        started = perf_counter()
        tag = f"verify-{window}"
        review_timing, rows = review(
            args.checkout,
            output,
            tag,
            manifests,
            window + 1,
            {},
            unique_id_key="id",
            payload_columns=["id", "text"],
            use_manifests=True,
        )
        needs_bound = len(rows) == window + 1
        evidence_tag = f"{tag}-evidence"
        try:
            evidence_timing, evidence = localize(
                args.checkout,
                output,
                evidence_tag,
                output / f"{tag}.parquet",
                reference,
                certify_tail=needs_bound,
            )
        except RuntimeError:
            log = (output / f"{evidence_tag}.log").read_text(encoding="utf-8")
            if "the pooled boundary can outrank the reranked queue" not in log:
                raise
            attempts.append({"window": window, "accepted": False, "seconds": perf_counter() - started})
            window *= 2
            continue
        assert evidence["id"].to_pylist() == full_order
        attempts.append(
            {
                "window": window,
                "accepted": True,
                "used_tail_bound": needs_bound,
                "seconds": perf_counter() - started,
                "review_seconds": review_timing["seconds"],
                "evidence_seconds": evidence_timing["seconds"],
            }
        )
        return attempts


def choose_window(args, validation, heldout):
    from tools.postprocess.contamination_reference_evidence import reference_evidence

    heldout_text = {text for row in heldout for text in (row.anchor, row.query)}
    separate = [row for row in validation if row.anchor not in heldout_text and row.query not in heldout_text]
    references, rows, _ = prepare(separate)
    path = args.output / "validation-reference.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for text in references:
            stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    best, pooled, lengths, _ = reference_evidence([row.query for row in rows], path, SIZE, "text")
    eligible = sorted(
        (i for i, hit in enumerate(pooled) if lengths[i] and hit / lengths[i] > THRESHOLD),
        key=lambda i: (pooled[i] / lengths[i], pooled[i]),
        reverse=True,
    )

    def exact(indices):
        return sorted(
            indices,
            key=lambda i: (best[i]["overlap_ratio"], best[i]["matching_ngram_count"]),
            reverse=True,
        )[:BUDGET]

    full = exact(eligible)
    for window in WINDOWS:
        if exact(eligible[:window]) == full:
            return window, {"validation_eligible": len(eligible), "validation_queue_matches_full": True}
    return WINDOWS[-1], {"validation_eligible": len(eligible), "validation_queue_matches_full": False}


def replay(args, name, manifests, reference, window, *, input_rows, positives, labels=None):
    output = args.output / name
    output.mkdir()
    samples = []
    expected = None
    for repeat in range(args.repeats):
        session = output / f"round-{repeat}"
        session.mkdir()
        methods = ["global", "shortlist"] if repeat % 2 == 0 else ["shortlist", "global"]
        measurements = {}
        for method in methods:
            capacity = BUDGET if method == "global" else window
            stage, queue = review(
                args.checkout,
                session,
                method,
                manifests,
                capacity,
                {},
                unique_id_key="id",
                payload_columns=["id", "text"],
                use_manifests=True,
            )
            record = {"review": stage, "seconds": stage["seconds"], "candidates": len(queue)}
            if method == "shortlist":
                score_file = session / "shortlist.parquet"
                evidence_stats, ranked = localize(args.checkout, session, "evidence", score_file, reference)
                record["reference_evidence"] = evidence_stats
                record["seconds"] += evidence_stats["seconds"]
                queue = ranked
            identities = queue["id"].to_pylist()
            assert len(identities) == BUDGET and len(set(identities)) == BUDGET
            record["exact_copies_reviewed"] = len(set(identities) & positives)
            if labels is not None:
                record["labels"] = metrics(labels, set(identities))
            measurements[method] = record
        samples.append(measurements)
        queues = [pq.read_table(session / f"{file}.parquet", columns=["id"]) for file in ("global", "evidence")]
        if expected is None:
            expected = queues
        assert all(left.equals(right) for left, right in zip(expected, queues, strict=True))

    _, rows = review(
        args.checkout,
        output,
        "boundary",
        manifests,
        window + 1,
        {},
        unique_id_key="id",
        payload_columns=["id", "text"],
        use_manifests=True,
    )
    if len(rows) <= window:
        certified = True
    else:
        cutoff = rows[STATS][-1].as_py()
        tail = pq.read_table(output / "round-0/evidence.parquet")["reference_evidence"][-1].as_py()
        # An earlier shortlist row also wins any tie in these two fields.
        certified = (tail["overlap_ratio"], tail["matching_ngram_count"]) >= (cutoff[RATIO], cutoff[COUNT])

    summary = {method: dict(samples[0][method]) for method in ("global", "shortlist")}
    for method in summary:
        summary[method]["median_seconds"] = median(sample[method]["seconds"] for sample in samples)
    results = {
        "reference_sha256": sha256(reference),
        "manifest_sha256": [sha256(path) for path in manifests],
        "candidate_window": window,
        "certified_against_pooled_upper_bound": certified,
        "summary": summary,
        "runs": samples,
    }
    full_review, all_rows = review(
        args.checkout,
        output,
        "all-eligible",
        manifests,
        input_rows,
        {},
        unique_id_key="id",
        payload_columns=["id", "text"],
        use_manifests=True,
    )
    full_pass, all_evidence = localize(
        args.checkout, output, "all-evidence", output / "all-eligible.parquet", reference, budget=None
    )
    assert len(all_evidence) == len(all_rows)
    full_order = rank_evidence(all_evidence, BUDGET)
    bounded_order = expected[1]["id"].to_pylist()
    row_positions = {row_id: i for i, row_id in enumerate(all_rows["id"].to_pylist(), start=1)}
    results["full_eligible_rows"] = len(all_rows)
    results["full_evidence_seconds"] = full_review["seconds"] + full_pass["seconds"]
    results["full_evidence_peak_rss_mib"] = full_pass["peak_process_tree_rss_mib"]
    results["minimum_window_matching_full_evidence_queue"] = max(row_positions[row_id] for row_id in full_order)
    results["shortlist_matches_full_evidence_order"] = bounded_order == full_order
    results["shortlist_overlap_with_full_evidence_queue"] = len(set(bounded_order) & set(full_order))
    results["adaptive_verified_attempts"] = certify_queue(args, output, manifests, reference, window, full_order)
    if labels is not None:
        results["full_evidence_queue_metrics"] = metrics(labels, set(full_order))
    return results


def run(args):
    args.output.mkdir(parents=True)
    validation = read_pairs(args.corpus, "validation")
    heldout = read_pairs(args.corpus, "test")
    _, rows, _ = prepare(heldout)
    window, validation_result = choose_window(args, validation, heldout)
    sample_ini = args.paws_run / "round-0-baseline"
    paws_manifests = [sample_ini / f"job-{i}.parquet" / "manifest.json" for i in range(4)]
    paws_copies = {row.row_id for row in rows if row.kind == "exact"}

    mixed_query = pq.read_table(args.mixed_query, columns=["id", "text"]).slice(0, 319)
    with args.mixed_reference.open(encoding="utf-8") as stream:
        assert mixed_query["text"].to_pylist() == [json.loads(next(stream))["text"] for _ in range(319)]
    mixed_copies = set(mixed_query["id"].to_pylist())

    result = {
        "integration_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
        ).strip(),
        "budget": BUDGET,
        "validation_window_grid": WINDOWS,
        "validation": validation_result,
        "heldout_pawsx": replay(
            args,
            "pawsx",
            paws_manifests,
            args.paws_run / "reference.jsonl",
            window,
            input_rows=len(rows),
            positives=paws_copies,
            labels=rows,
        ),
        "mixed_35189": replay(
            args,
            "mixed",
            [args.mixed_manifest],
            args.mixed_reference,
            window,
            input_rows=pq.read_metadata(args.mixed_query).num_rows,
            positives=mixed_copies,
        ),
    }
    (args.output / "reference-evidence-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name in ("heldout_pawsx", "mixed_35189"):
        report = result[name]
        print(name, "window", window, "certified", report["certified_against_pooled_upper_bound"], flush=True)
        for policy, metrics_result in report["summary"].items():
            print(policy, metrics_result["median_seconds"], metrics_result["exact_copies_reviewed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkout", "corpus", "paws-run", "mixed-manifest", "mixed-reference", "mixed-query", "output"):
        parser.add_argument(f"--{flag}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
