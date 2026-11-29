"""Score and analyze the frozen SC G2 VLM run without changing any input."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

CONDITIONS = ("R0", "R1", "R2", "R3")
LABELS = ("A", "B", "C", "D")
EXPERIMENT = "blink_representation_controlled_sc_only_v1"
BOOTSTRAP_ITERATIONS = 100000
PERMUTATION_ITERATIONS = 20000
SEED = 20261129


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def mean(values):
    return sum(values) / len(values) if values else None


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap(left, right, iterations=BOOTSTRAP_ITERATIONS):
    n = len(left)
    rng = random.Random(SEED)
    diffs = []
    for _ in range(iterations):
        total = 0
        for _ in range(n):
            index = rng.randrange(n)
            total += int(right[index]) - int(left[index])
        diffs.append(total / n)
    diffs.sort()
    return [diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]]


def paired_compare(rows, left, right):
    by_left = {row["sample_id"]: row for row in rows if row["condition"] == left}
    by_right = {row["sample_id"]: row for row in rows if row["condition"] == right}
    sample_ids = sorted(set(by_left) & set(by_right))
    left_values = [int(by_left[sample]["correct"]) for sample in sample_ids]
    right_values = [int(by_right[sample]["correct"]) for sample in sample_ids]
    b = sum(1 for a, c in zip(left_values, right_values) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(left_values, right_values) if a == 0 and c == 1)
    both = sum(1 for a, c in zip(left_values, right_values) if a == 1 and c == 1)
    neither = sum(1 for a, c in zip(left_values, right_values) if a == 0 and c == 0)
    n = len(sample_ids)
    return {
        "left": left,
        "right": right,
        "paired_samples": n,
        "left_correct": sum(left_values),
        "right_correct": sum(right_values),
        "left_accuracy": sum(left_values) / n if n else None,
        "right_accuracy": sum(right_values) / n if n else None,
        "right_minus_left": (sum(right_values) - sum(left_values)) / n if n else None,
        "left_wilson_95": wilson(sum(left_values), n),
        "right_wilson_95": wilson(sum(right_values), n),
        "transitions": {"both_correct": both, "left_only": b, "right_only": c, "neither_correct": neither},
        "discordant_pairs": b + c,
        "mcnemar_exact_two_sided_p": exact_mcnemar(b, c),
        "paired_bootstrap_95_ci_right_minus_left": paired_bootstrap(left_values, right_values),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "bootstrap_seed": SEED,
        "method": "exact two-sided McNemar; percentile paired bootstrap over 24 samples",
    }


def parse_answer(text):
    import re
    stripped = text.strip()
    strict = re.fullmatch(r"\(([A-H])\)", stripped)
    if strict and strict.group(1) in LABELS:
        return {"label": "(" + strict.group(1) + ")", "valid": True, "parse_mode": "strict", "strict_format": True}
    matches = re.findall(r"\(([A-H])\)", text)
    if matches and matches[-1] in LABELS:
        return {"label": "(" + matches[-1] + ")", "valid": True, "parse_mode": "official_last_label", "strict_format": False}
    return {"label": None, "valid": False, "parse_mode": "invalid", "strict_format": False}


def load_rows(packet: Path, run: Path):
    manifest = read_json(packet / "request_manifest.json")
    tool = read_json(packet / "evaluator_only" / "tool_only_results.json")
    dift = {row["sample_id"]: row for row in tool["samples"]}
    responses = {}
    path = run / "responses.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                responses[row["request_id"]] = row
    rows = []
    for request in manifest["requests"]:
        sample = request["sample_id"]
        response = responses.get(request["request_id"])
        raw_text = response.get("raw_text", "") if response else ""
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
            "completed": response is not None,
            "latency_ms": response.get("latency_ms") if response else None,
            "input_tokens": response.get("input_tokens") if response else None,
            "output_tokens": response.get("output_tokens") if response else None,
            "visual_tokens": response.get("visual_tokens") if response else None,
            "gpu_time_s": response.get("gpu_time_s") if response else None,
            "peak_allocated_bytes": response.get("peak_allocated_bytes") if response else None,
            "vision_tensor_sha256": response.get("vision_tensor_sha256") if response else None,
            "image_seen": response.get("image_seen") if response else None,
        })
    return manifest, rows, dift, responses


def condition_summary(rows):
    out = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        out[condition] = {
            "requests": len(selected),
            "completed": sum(row["completed"] for row in selected),
            "correct": sum(row["correct"] for row in selected),
            "accuracy_all": sum(row["correct"] for row in selected) / len(selected) if selected else None,
            "accuracy_wilson_95": wilson(sum(row["correct"] for row in selected), len(selected)),
            "valid": sum(row["valid"] for row in selected),
            "invalid": sum(not row["valid"] for row in selected),
            "valid_rate": sum(row["valid"] for row in selected) / len(selected) if selected else None,
            "correct_given_valid": (
                sum(row["correct"] for row in selected) / sum(row["valid"] for row in selected)
                if sum(row["valid"] for row in selected) else None
            ),
            "strict_format": sum(row["strict_format"] for row in selected),
            "parse_modes": dict(Counter(row["parse_mode"] for row in selected)),
            "answer_distribution": dict(Counter(row["label"] if row["valid"] else "INVALID" for row in selected)),
            "by_answer_position": {
                label: {
                    "samples": sum(row["answer"] == label for row in selected),
                    "correct": sum(row["answer"] == label and row["correct"] for row in selected),
                }
                for label in LABELS
            },
        }
    return out


def dift_analysis(rows, dift):
    analysis = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        corrected = [row for row in selected if not row["dift_correct"] and row["correct"]]
        corrupted = [row for row in selected if row["dift_correct"] and not row["correct"]]
        agreed = [row for row in selected if row["valid"] and row["label"].strip("()") == row["dift_prediction"]]
        top2 = [row for row in selected if row["valid"] and row["label"].strip("()") in row["dift_top2"]]
        recovered = [row for row in selected if row["correct"] and row["dift_rank"] in (3, 4)]
        by_rank = {}
        for rank in (1, 2, 3, 4):
            subset = [row for row in selected if row["dift_rank"] == rank]
            by_rank[str(rank)] = {
                "samples": len(subset),
                "vlm_correct": sum(row["correct"] for row in subset),
                "vlm_valid": sum(row["valid"] for row in subset),
            }
        analysis[condition] = {
            "n": len(selected),
            "dift_correct": sum(row["dift_correct"] for row in selected),
            "corrected_dift_errors": len(corrected),
            "corrected_samples": [row["sample_id"] for row in corrected],
            "corrupted_dift_correct_predictions": len(corrupted),
            "corrupted_samples": [row["sample_id"] for row in corrupted],
            "net_correction": len(corrected) - len(corrupted),
            "net_correction_per_24": (len(corrected) - len(corrupted)) / 24,
            "agreement_with_dift_top1": len(agreed),
            "agreement_rate": len(agreed) / 24,
            "selected_dift_top2": len(top2),
            "recovered_answers_ranked_third_or_fourth": len(recovered),
            "recovered_samples": [row["sample_id"] for row in recovered],
            "by_dift_rank": by_rank,
        }
    cases = {}
    for sample in ("brc-sc-03", "brc-sc-14", *[row["sample_id"] for row in rows if row["condition"] == "R0" and not row["dift_correct"]]):
        if sample in cases:
            continue
        subset = {row["condition"]: row for row in rows if row["sample_id"] == sample}
        cases[sample] = {
            "answer": subset["R0"]["answer"],
            "dift_prediction": subset["R0"]["dift_prediction"],
            "dift_correct": subset["R0"]["dift_correct"],
            "dift_scores": subset["R0"]["dift_scores"],
            "dift_margin": subset["R0"]["dift_margin"],
            "dift_rank": subset["R0"]["dift_rank"],
            "arms": {
                condition: {
                    "raw_text": subset[condition]["raw_text"],
                    "valid": subset[condition]["valid"],
                    "label": subset[condition]["label"],
                    "correct": subset[condition]["correct"],
                }
                for condition in CONDITIONS
            },
        }
    return analysis, cases


def rankdata(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def pearson(left, right):
    if len(left) < 2:
        return None
    mean_left = mean(left)
    mean_right = mean(right)
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    denominator = math.sqrt(sum((a - mean_left) ** 2 for a in left) * sum((b - mean_right) ** 2 for b in right))
    return numerator / denominator if denominator else None


def spearman_permutation(values, labels, iterations=PERMUTATION_ITERATIONS):
    ranks = rankdata(values)
    observed = pearson(ranks, labels)
    if observed is None:
        return {"rho": None, "permutation_two_sided_p": None}
    rng = random.Random(SEED + 1)
    shuffled = list(labels)
    extreme = 0
    for _ in range(iterations):
        rng.shuffle(shuffled)
        rho = pearson(ranks, shuffled)
        if rho is not None and abs(rho) >= abs(observed) - 1e-15:
            extreme += 1
    return {"rho": observed, "permutation_two_sided_p": (extreme + 1) / (iterations + 1), "permutations": iterations}


def auc(values, labels):
    positives = [value for value, label in zip(values, labels) if label]
    negatives = [value for value, label in zip(values, labels) if not label]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return wins / (len(positives) * len(negatives))


def margin_analysis(rows):
    analysis = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        margins = [row["dift_margin"] for row in selected]
        correct = [row["correct"] for row in selected]
        dift_correct = [row["dift_correct"] for row in selected]
        corrected = [not row["dift_correct"] and row["correct"] for row in selected]
        degraded = [row["dift_correct"] and not row["correct"] for row in selected]
        analysis[condition] = {
            "mean_dift_margin_correct": mean([margin for margin, flag in zip(margins, correct) if flag]),
            "mean_dift_margin_incorrect": mean([margin for margin, flag in zip(margins, correct) if not flag]),
            "median_dift_margin_correct": median([margin for margin, flag in zip(margins, correct) if flag]),
            "median_dift_margin_incorrect": median([margin for margin, flag in zip(margins, correct) if not flag]),
            "auc_dift_margin_for_vlm_correct": auc(margins, correct),
            "spearman_dift_margin_vs_vlm_correct": spearman_permutation(margins, [int(value) for value in correct]),
            "mean_dift_margin_dift_correct": mean([margin for margin, flag in zip(margins, dift_correct) if flag]),
            "mean_dift_margin_dift_incorrect": mean([margin for margin, flag in zip(margins, dift_correct) if not flag]),
            "auc_dift_margin_for_dift_correct": auc(margins, dift_correct),
            "mean_dift_margin_corrected": mean([margin for margin, flag in zip(margins, corrected) if flag]),
            "mean_dift_margin_not_corrected": mean([margin for margin, flag in zip(margins, corrected) if not flag]),
            "mean_dift_margin_degraded": mean([margin for margin, flag in zip(margins, degraded) if flag]),
            "mean_dift_margin_not_degraded": mean([margin for margin, flag in zip(margins, degraded) if not flag]),
        }
        if condition in ("R2", "R3"):
            other = "R3" if condition == "R2" else "R2"
            by_sample = {row["sample_id"]: row for row in selected}
            other_by_sample = {row["sample_id"]: row for row in rows if row["condition"] == other}
            benefit = [by_sample[sample]["correct"] and not other_by_sample[sample]["correct"] for sample in by_sample]
            analysis[condition]["benefit_vs_" + other] = {
                "samples": [sample for sample, flag in zip(by_sample, benefit) if flag],
                "mean_dift_margin_benefit": mean([margin for margin, flag in zip(margins, benefit) if flag]),
                "mean_dift_margin_no_benefit": mean([margin for margin, flag in zip(margins, benefit) if not flag]),
                "auc_dift_margin_for_benefit": auc(margins, benefit),
            }
    return {
        "label": "exploratory_retrospective",
        "warning": "No threshold was selected or optimized; these are descriptive associations on 24 samples.",
        "by_condition": analysis,
    }


def cost_analysis(packet, run, rows, manifest, responses):
    resource = read_json(packet / "resource_usage.json")
    summary = read_json(run / "run_summary.json")
    usage = read_json(run / "kernel_usage.json") if (run / "kernel_usage.json").is_file() else {}
    by_condition = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition and row["completed"]]
        latencies = [row["latency_ms"] for row in selected]
        by_condition[condition] = {
            "requests": len(selected),
            "input_tokens": sum(row["input_tokens"] for row in selected),
            "output_tokens": sum(row["output_tokens"] for row in selected),
            "visual_tokens": sum(row["visual_tokens"] for row in selected),
            "mean_input_tokens": mean([row["input_tokens"] for row in selected]),
            "mean_output_tokens": mean([row["output_tokens"] for row in selected]),
            "mean_visual_tokens": mean([row["visual_tokens"] for row in selected]),
            "mean_latency_ms": mean(latencies),
            "median_latency_ms": median(latencies),
            "p95_latency_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else None,
            "gpu_time_s": sum(row["gpu_time_s"] for row in selected),
            "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in selected), default=None),
        }
    dift_gpu = float(resource.get("dift_gpu_wall_time_seconds") or 0.0)
    dift_allocated = float(resource.get("allocated_gpu_device_time_seconds") or 0.0)
    per_sample_gpu = dift_gpu / 24 if dift_gpu else None
    per_sample_allocated = dift_allocated / 24 if dift_allocated else None
    model_gpu = sum(row["gpu_time_s"] for row in rows if row["completed"])
    return {
        "request_accounting": {
            "authorized": 96,
            "attempted": summary.get("attempted"),
            "completed": summary.get("completed"),
            "remaining": summary.get("remaining"),
            "automatic_retries": 0,
            "manifest_executed_requests": sum(1 for row in manifest["requests"] if row["executed"]),
            "frozen_manifest_executed_field": "false for all rows; execution is recorded in responses.jsonl, not by mutating the frozen manifest",
        },
        "g2": {
            "wall_seconds": usage.get("wall_seconds"),
            "allocated_devices": usage.get("allocated_devices"),
            "allocated_device_seconds": usage.get("allocated_device_seconds"),
            "allocated_device_hours": usage.get("allocated_device_hours"),
            "gpu_active_seconds": usage.get("gpu_active_seconds"),
            "model_load_seconds": usage.get("model_load_seconds"),
            "peak_allocated_bytes": usage.get("peak_allocated_bytes"),
            "peak_reserved_bytes": usage.get("peak_reserved_bytes"),
            "budget_device_seconds": usage.get("budget_device_seconds"),
            "within_budget": usage.get("within_budget"),
        },
        "by_condition": by_condition,
        "cached_offline_dift": {
            "source": "G1 successful DIFT stages in the frozen packet resource_usage.json",
            "dift_gpu_wall_seconds": dift_gpu,
            "allocated_gpu_device_time_seconds": dift_allocated,
            "kaggle_kernel_wall_seconds": resource.get("kaggle_kernel_wall_time_seconds"),
            "per_sample_gpu_seconds": per_sample_gpu,
            "per_sample_allocated_device_seconds": per_sample_allocated,
            "per_tool_request_amortized_gpu_seconds": per_sample_gpu,
            "hypothetical_online_recompute_48_requests_gpu_seconds": per_sample_gpu * 48 if per_sample_gpu else None,
            "note": "Observed R2/R3 latency excludes DIFT preprocessing because the maps were cached offline. The 48-request recompute figure is a hypothetical upper-bound-style accounting, not an observed cost.",
        },
        "end_to_end_tool_assisted": {
            "R2_model_only_gpu_seconds": by_condition["R2"]["gpu_time_s"],
            "R3_model_only_gpu_seconds": by_condition["R3"]["gpu_time_s"],
            "R2_plus_cached_dift_amortized_gpu_seconds": by_condition["R2"]["gpu_time_s"] + (per_sample_gpu * 24 if per_sample_gpu else 0),
            "R3_plus_cached_dift_amortized_gpu_seconds": by_condition["R3"]["gpu_time_s"] + (per_sample_gpu * 24 if per_sample_gpu else 0),
            "note": "The same 24 cached DIFT maps are shared by R2 and R3; attribution is per 24 tool-assisted samples, not double-counted per arm.",
        },
        "g1_reference": {
            "dift_gpu_wall_seconds": dift_gpu,
            "allocated_gpu_device_time_seconds": dift_allocated,
            "kaggle_kernel_wall_seconds": resource.get("kaggle_kernel_wall_time_seconds"),
            "peak_allocated_bytes": resource.get("gpu_peak_allocated_bytes"),
            "peak_reserved_bytes": resource.get("gpu_peak_reserved_bytes"),
            "vlm_requests": resource.get("vlm_requests"),
        },
        "model_only_total_gpu_seconds": model_gpu,
        "cost_scope_note": "G2 model cost is measured; DIFT cost is cached offline from G1 and separately attributed. No paid GPU or training cost exists.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    packet, run, out = args.packet.resolve(), args.run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest, rows, dift, responses = load_rows(packet, run)
    summary = {
        "schema_version": "blink-sc-g2-analysis-v1",
        "experiment_id": EXPERIMENT,
        "completed_requests": sum(row["completed"] for row in rows),
        "expected_requests": len(manifest["requests"]),
        "all_requests_present": all(row["completed"] for row in rows),
        "conditions": condition_summary(rows),
        "primary_R3_vs_R2": paired_compare(rows, "R2", "R3"),
        "secondary_exploratory": {
            "R1_vs_R0": paired_compare(rows, "R0", "R1"),
            "R2_vs_R1": paired_compare(rows, "R1", "R2"),
            "R3_vs_R1": paired_compare(rows, "R1", "R3"),
            "R2_vs_DIFT": None,
            "R3_vs_DIFT": None,
        },
        "notes": {
            "primary": "R3 vs R2 is the only pre-specified primary comparison.",
            "secondary": "R1 vs R0, R2 vs R1, and R3 vs R1 are exploratory; non-significance is not equivalence.",
            "information_access": "R2 and R3 share a canonical record but expose different projections; R3-R2 is not a pure representation effect.",
        },
    }
    # DIFT comparisons are computed with a synthetic condition row set.
    dift_rows = []
    for row in rows:
        if row["condition"] == "R0":
            copy = dict(row)
            copy["condition"] = "DIFT"
            copy["valid"] = True
            copy["label"] = "(" + row["dift_prediction"] + ")"
            copy["correct"] = bool(row["dift_correct"])
            dift_rows.append(copy)
    combined = rows + dift_rows
    summary["secondary_exploratory"]["R2_vs_DIFT"] = paired_compare(combined, "DIFT", "R2")
    summary["secondary_exploratory"]["R3_vs_DIFT"] = paired_compare(combined, "DIFT", "R3")
    dift_summary, cases = dift_analysis(rows, dift)
    summary["dift_correction_degradation"] = dift_summary
    summary["dift_cases"] = cases
    dift_correct_total = sum(row["dift_correct"] for row in rows if row["condition"] == "R0")
    summary["dift_reference"] = {
        "correct": dift_correct_total,
        "accuracy": dift_correct_total / 24,
        "wilson_95": wilson(dift_correct_total, 24),
        "source": "frozen evaluator_only/tool_only_results.json; used only after generation",
    }
    summary["dift_correct"] = dift_correct_total
    summary["dift_accuracy"] = dift_correct_total / 24
    summary["dift_wilson_95"] = wilson(dift_correct_total, 24)
    summary["margin_analysis"] = margin_analysis(rows)
    summary["cost"] = cost_analysis(packet, run, rows, manifest, responses)
    summary["response_identity"] = {
        "response_file_sha256": __import__("hashlib").sha256((run / "responses.jsonl").read_bytes()).hexdigest() if (run / "responses.jsonl").is_file() else None,
        "run_summary_status": read_json(run / "run_summary.json").get("status") if (run / "run_summary.json").is_file() else None,
    }
    write_json(out / "summary.json", summary)
    with (out / "per_request.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["request_id", "sample_id", "condition", "answer", "dift_prediction", "dift_correct", "dift_margin", "dift_rank", "valid", "label", "correct", "completed", "raw_text"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({
        "completed": summary["completed_requests"],
        "all_present": summary["all_requests_present"],
        "primary": summary["primary_R3_vs_R2"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
