"""Prepared analysis for the frozen 72-request compact-cue manifest.

This script is for a future separately authorized scored run. It refuses to run
unless all 72 requests are present and completed. It computes per-arm accuracy,
paired R3-R1 (primary), R1-R0, R3-DIFT, exact McNemar, paired bootstrap CIs,
answer-position distributions, DIFT correction/degradation, DIFT top-1
agreement, rank-3/4 recovery, latency, and end-to-end cost. It never changes a
frozen row.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_blink_sc_g2 import (  # noqa: E402
    LABELS,
    exact_mcnemar,
    mean,
    median,
    paired_compare,
    parse_answer,
    wilson,
    write_json,
)

CONDITIONS = ("R0", "R1", "R3")
SAMPLES = 24
EXPECTED_REQUESTS = 72


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(manifest_path: Path, evaluator_path: Path, run: Path):
    manifest = read_json(manifest_path)
    require(len(manifest.get("requests", [])) == EXPECTED_REQUESTS, "manifest is not 72 rows")
    require(manifest.get("executable") is True, "manifest is not frozen executable")
    require(manifest.get("authorized_scored_requests") == 0, "manifest authorization field changed")
    tool = read_json(evaluator_path)
    dift = {row["sample_id"]: row for row in tool["samples"]}
    responses = {}
    path = run / "responses.jsonl"
    require(path.is_file(), "responses.jsonl is missing")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            responses[row["request_id"]] = row
    require(len(responses) == EXPECTED_REQUESTS, f"expected 72 responses, got {len(responses)}")
    rows = []
    for request in manifest["requests"]:
        sample = request["sample_id"]
        response = responses.get(request["request_id"])
        require(response is not None, "missing response: " + request["request_id"])
        raw_text = response.get("raw_text", "")
        parsed = parse_answer(raw_text)
        reference = dift[sample]
        rows.append({
            "request_id": request["request_id"],
            "sample_id": sample,
            "condition": request["condition"],
            "answer": reference["answer"],
            "dift_prediction": reference["prediction"],
            "dift_correct": bool(reference["correct"]),
            "dift_scores": reference["scores"],
            "dift_margin": reference["top_second_margin"],
            "dift_rank": sorted(LABELS, key=lambda label: (-reference["scores"][label], label)).index(reference["answer"]) + 1,
            "dift_top2": sorted(LABELS, key=lambda label: (-reference["scores"][label], label))[:2],
            "raw_text": raw_text,
            "valid": parsed["valid"],
            "label": parsed["label"],
            "parse_mode": parsed["parse_mode"],
            "strict_format": parsed["strict_format"],
            "correct": bool(parsed["valid"] and parsed["label"] == "(" + reference["answer"] + ")"),
            "completed": True,
            "latency_ms": response.get("latency_ms"),
            "input_tokens": response.get("input_tokens"),
            "output_tokens": response.get("output_tokens"),
            "visual_tokens": response.get("visual_tokens"),
            "gpu_time_s": response.get("gpu_time_s"),
            "peak_allocated_bytes": response.get("peak_allocated_bytes"),
            "peak_reserved_bytes": response.get("peak_reserved_bytes"),
            "vision_tensor_sha256": response.get("vision_tensor_sha256"),
            "image_seen": response.get("image_seen"),
        })
    return manifest, rows, dift


def condition_summary(rows):
    out = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        require(len(selected) == SAMPLES, f"{condition} does not have 24 rows")
        correct = sum(row["correct"] for row in selected)
        out[condition] = {
            "requests": len(selected),
            "completed": sum(row["completed"] for row in selected),
            "correct": correct,
            "accuracy": correct / len(selected),
            "wilson_95": wilson(correct, len(selected)),
            "valid": sum(row["valid"] for row in selected),
            "invalid": sum(not row["valid"] for row in selected),
            "valid_rate": sum(row["valid"] for row in selected) / len(selected),
            "correct_given_valid": correct / sum(row["valid"] for row in selected) if sum(row["valid"] for row in selected) else None,
            "strict_format": sum(row["strict_format"] for row in selected),
            "parse_modes": dict(Counter(row["parse_mode"] for row in selected)),
            "answer_distribution": dict(Counter(row["label"] if row["valid"] else "INVALID" for row in selected)),
            "by_answer_position": {
                label: {
                    "samples": sum(row["answer"] == label for row in selected),
                    "correct": sum(row["answer"] == label and row["correct"] for row in selected),
                    "accuracy": (sum(row["answer"] == label and row["correct"] for row in selected)
                                 / max(1, sum(row["answer"] == label for row in selected))),
                }
                for label in LABELS
            },
            "latency_ms": {
                "mean": mean([row["latency_ms"] for row in selected if row["latency_ms"] is not None]),
                "median": median([row["latency_ms"] for row in selected if row["latency_ms"] is not None]),
                "p95": sorted(row["latency_ms"] for row in selected if row["latency_ms"] is not None)[int(0.95 * (len(selected) - 1))],
            },
            "gpu_time_s": sum(row["gpu_time_s"] for row in selected if row["gpu_time_s"] is not None),
            "input_tokens": sum(row["input_tokens"] for row in selected if row["input_tokens"] is not None),
            "output_tokens": sum(row["output_tokens"] for row in selected if row["output_tokens"] is not None),
            "visual_tokens": sum(row["visual_tokens"] for row in selected if row["visual_tokens"] is not None),
            "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in selected if row["peak_allocated_bytes"] is not None), default=None),
            "peak_reserved_bytes": max((row.get("peak_reserved_bytes") for row in selected if row.get("peak_reserved_bytes") is not None), default=None),
        }
    return out


def sample_label(row):
    if not row["valid"] or row["label"] is None:
        return None
    return row["label"].strip("()")


def dift_analysis(rows):
    selected = [row for row in rows if row["condition"] == "R3"]
    corrected = [row for row in selected if not row["dift_correct"] and row["correct"]]
    corrupted = [row for row in selected if row["dift_correct"] and not row["correct"]]
    agreed = [row for row in selected if row["valid"] and row["label"].strip("()") == row["dift_prediction"]]
    agreed_top2 = [row for row in selected if sample_label(row) in row["dift_top2"]]
    recovered = [row for row in selected if row["correct"] and row["dift_rank"] in (3, 4)]
    by_rank = {}
    for rank in (1, 2, 3, 4):
        subset = [row for row in selected if row["dift_rank"] == rank]
        by_rank[str(rank)] = {"samples": len(subset), "r3_correct": sum(row["correct"] for row in subset),
                              "r3_valid": sum(row["valid"] for row in subset)}
    by_condition = {(row["sample_id"], row["condition"]): row for row in rows}
    per_sample = []
    transition_counts = {"corrected": 0, "corrupted": 0, "maintained_correct": 0, "maintained_wrong": 0}
    for r3 in sorted(selected, key=lambda item: item["sample_id"]):
        r0 = by_condition[(r3["sample_id"], "R0")]
        r1 = by_condition[(r3["sample_id"], "R1")]
        if r3["dift_correct"] and r3["correct"]:
            transition = "maintained_correct"
        elif r3["dift_correct"] and not r3["correct"]:
            transition = "corrupted"
        elif not r3["dift_correct"] and r3["correct"]:
            transition = "corrected"
        else:
            transition = "maintained_wrong"
        transition_counts[transition] += 1
        if not r1["correct"] and r3["correct"]:
            r1_to_r3 = "corrected"
        elif r1["correct"] and not r3["correct"]:
            r1_to_r3 = "corrupted"
        elif r1["correct"]:
            r1_to_r3 = "maintained_correct"
        else:
            r1_to_r3 = "maintained_wrong"
        per_sample.append({
            "sample_id": r3["sample_id"],
            "answer": r3["answer"],
            "dift_prediction": r3["dift_prediction"],
            "dift_correct": r3["dift_correct"],
            "dift_rank": r3["dift_rank"],
            "dift_top2": r3["dift_top2"],
            "dift_scores": r3["dift_scores"],
            "dift_confidence_margin": r3["dift_margin"],
            "r0_label": sample_label(r0),
            "r0_correct": r0["correct"],
            "r1_label": sample_label(r1),
            "r1_correct": r1["correct"],
            "r3_label": sample_label(r3),
            "r3_correct": r3["correct"],
            "r3_valid": r3["valid"],
            "r3_raw_text": r3["raw_text"],
            "dift_to_r3_transition": transition,
            "r1_to_r3_transition": r1_to_r3,
            "agrees_with_dift_top1": sample_label(r3) == r3["dift_prediction"],
            "agrees_with_dift_top2": sample_label(r3) in r3["dift_top2"],
        })
    specific = {sample: next(item for item in per_sample if item["sample_id"] == sample)
                for sample in ("brc-sc-03", "brc-sc-14")}
    return {
        "n": len(selected),
        "dift_errors": SAMPLES - sum(row["dift_correct"] for row in selected),
        "dift_correct": sum(row["dift_correct"] for row in selected),
        "r3_correct": sum(row["correct"] for row in selected),
        "corrected_dift_errors_out_of_10": len(corrected),
        "corrected_dift_errors": len(corrected),
        "corrected_samples": [row["sample_id"] for row in corrected],
        "corrupted_dift_correct_predictions_out_of_14": len(corrupted),
        "corrupted_dift_correct_predictions": len(corrupted),
        "corrupted_samples": [row["sample_id"] for row in corrupted],
        "net_improvement_over_dift": len(corrected) - len(corrupted),
        "net_correction": len(corrected) - len(corrupted),
        "agreement_with_dift_top1": len(agreed),
        "agreement_rate": len(agreed) / SAMPLES,
        "agreement_with_dift_top2": len(agreed_top2),
        "agreement_top2_rate": len(agreed_top2) / SAMPLES,
        "recovered_answers_ranked_third_or_fourth": len(recovered),
        "recovered_samples": [row["sample_id"] for row in recovered],
        "by_dift_rank": by_rank,
        "transition_counts": transition_counts,
        "per_sample_predictions": per_sample,
        "specific_cases": specific,
        "copying_caveat": "Agreement with DIFT top-1 is not evidence of additional reasoning; copying the DIFT prediction is recorded only as agreement.",
    }


def cost_analysis(packet: Path, run: Path, rows):
    resource = read_json(packet / "resource_usage.json")
    usage = read_json(run / "kernel_usage.json") if (run / "kernel_usage.json").is_file() else {}
    by_condition = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            "model_gpu_seconds": sum(row["gpu_time_s"] for row in selected if row["gpu_time_s"] is not None),
            "model_mean_latency_ms": mean([row["latency_ms"] for row in selected if row["latency_ms"] is not None]),
            "input_tokens": sum(row["input_tokens"] for row in selected if row["input_tokens"] is not None),
            "output_tokens": sum(row["output_tokens"] for row in selected if row["output_tokens"] is not None),
            "visual_tokens": sum(row["visual_tokens"] for row in selected if row["visual_tokens"] is not None),
            "peak_allocated_bytes": max((row.get("peak_allocated_bytes") for row in selected if row.get("peak_allocated_bytes") is not None), default=None),
            "peak_reserved_bytes": max((row.get("peak_reserved_bytes") for row in selected if row.get("peak_reserved_bytes") is not None), default=None),
        }
    dift_wall = float(resource.get("dift_gpu_wall_time_seconds") or 0.0)
    dift_alloc = float(resource.get("allocated_gpu_device_time_seconds") or 0.0)
    per_sample_wall = dift_wall / SAMPLES if dift_wall else None
    per_sample_alloc = dift_alloc / SAMPLES if dift_alloc else None
    r3_model = by_condition["R3"]["model_gpu_seconds"]
    return {
        "cached_dift": {
            "dift_gpu_wall_seconds": dift_wall,
            "allocated_gpu_device_seconds": dift_alloc,
            "per_sample_gpu_wall_seconds": per_sample_wall,
            "per_sample_allocated_device_seconds": per_sample_alloc,
            "note": "Frozen G1 DIFT preprocessing is cached and is not rerun; R3 latency excludes this cached offline cost.",
        },
        "by_condition": by_condition,
        "R3_plus_cached_dift_amortized_gpu_seconds": r3_model + (per_sample_wall * SAMPLES if per_sample_wall else 0.0),
        "R3_plus_cached_dift_amortized_allocated_device_seconds": r3_model + (per_sample_alloc * SAMPLES if per_sample_alloc else 0.0),
        "hypothetical_online_dift_recompute_24_gpu_seconds": (per_sample_wall * SAMPLES if per_sample_wall else None),
        "note": "The online-recompute figure is hypothetical; the experiment uses the frozen cached DIFT maps.",
        "kernel_usage": usage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True, help="frozen G1 packet containing evaluator_only and resource_usage")
    parser.add_argument("--manifest", type=Path, required=True, help="frozen executable 72-row manifest")
    parser.add_argument("--run", type=Path, required=True, help="future completed run directory with responses.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    out = args.out.resolve()
    manifest, rows, dift = load_rows(args.manifest.resolve(), packet / "evaluator_only/tool_only_results.json", args.run.resolve())
    require(len({row["sample_id"] for row in rows}) == SAMPLES, "sample set changed")
    require([(row["sample_id"], row["condition"]) for row in rows] ==
            [(sample, condition) for sample in manifest["sample_ids"] for condition in CONDITIONS],
            "rows are not sample-major R0/R1/R3")
    by_condition = condition_summary(rows)
    dift_rows = []
    for sample in manifest["sample_ids"]:
        r3 = next(row for row in rows if row["sample_id"] == sample and row["condition"] == "R3")
        dift_rows.append({**r3, "condition": "DIFT", "correct": r3["dift_correct"]})
    primary = paired_compare(rows, "R1", "R3")
    secondary_r1_r0 = paired_compare(rows, "R0", "R1")
    secondary_r3_r0 = paired_compare(rows, "R0", "R3")
    r3_dift = paired_compare(dift_rows + [row for row in rows if row["condition"] == "R3"], "DIFT", "R3")
    cost = cost_analysis(packet, args.run.resolve(), rows)
    run_summary = read_json(args.run.resolve() / "run_summary.json")
    execution = {
        "status": run_summary.get("status"),
        "attempts_started": run_summary.get("attempts_started"),
        "completed": run_summary.get("completed"),
        "automatic_retries": run_summary.get("automatic_retries"),
        "allocated_device_seconds": run_summary.get("accounting", {}).get("allocated_device_seconds"),
        "allocated_device_hours": run_summary.get("accounting", {}).get("allocated_device_hours"),
        "within_budget": run_summary.get("accounting", {}).get("within_budget"),
    }
    require(execution["attempts_started"] == EXPECTED_REQUESTS, "attempt count is not 72")
    require(execution["completed"] == EXPECTED_REQUESTS, "completed count is not 72")
    require(execution["automatic_retries"] == 0, "automatic retries reported")
    summary = {
        "schema_version": "blink-sc-compact-cue-analysis-v1",
        "experiment_id": "blink_sc_compact_cue_utility_v1",
        "status": "COMPLETE_72_OF_72",
        "manifest_sha256": __import__("hashlib").sha256(args.manifest.resolve().read_bytes()).hexdigest(),
        "samples": 24,
        "requests": 72,
        "conditions": list(CONDITIONS),
        "execution": execution,
        "by_condition": by_condition,
        "primary_R3_vs_R1": primary,
        "secondary_R1_vs_R0": secondary_r1_r0,
        "secondary_R3_vs_R0": secondary_r3_r0,
        "secondary_R3_vs_DIFT_tool_only": r3_dift,
        "dift_correction_R3": dift_analysis(rows),
        "answer_position_balance": {
            condition: by_condition[condition]["by_answer_position"] for condition in CONDITIONS
        },
        "cost": cost,
        "interpretation": {
            "label": "exploratory_development_evidence",
            "no_accuracy_or_significance_stopping_rule": True,
            "no_isolated_compact_vs_dense_claim": True,
            "dift_tool_only_baseline_preserved": "14/24 (0.5833333333333334)",
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    with (out / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["request_id", "sample_id", "condition", "answer", "dift_prediction", "dift_correct", "dift_rank", "valid", "label", "correct", "latency_ms", "gpu_time_s", "input_tokens", "output_tokens", "visual_tokens", "peak_allocated_bytes", "raw_text"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"primary": primary, "by_condition": by_condition, "dift": summary["dift_correction_R3"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
