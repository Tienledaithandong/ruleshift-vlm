"""Render the five required G2 reports from the frozen analysis summary."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

CONDITIONS = ("R0", "R1", "R2", "R3")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def f(value, digits=4):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0:
            return "0"
        return f"{value:.{digits}f}"
    return str(value)


def pct(value, digits=1):
    return "NA" if value is None else f"{100 * value:.{digits}f}%"


def ci(pair, digits=3):
    if not pair or pair[0] is None:
        return "NA"
    return f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def cell(row):
    if not row or not row.get("valid"):
        return "INVALID"
    return ("(" + row["label"].strip("()") + ")") + (" OK" if row["correct"] else " X")


def load_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def matrix(rows):
    by = defaultdict(dict)
    for row in rows:
        row["correct_bool"] = str(row["correct"]).lower() == "true"
        row["valid_bool"] = str(row["valid"]).lower() == "true"
        by[row["sample_id"]][row["condition"]] = row
    return by


def section_primary(summary):
    primary = summary["primary_R3_vs_R2"]
    return "\n".join([
        "## Primary comparison: R3 vs R2",
        "",
        table(
            ["Quantity", "R3 vs R2"],
            [
                ["Paired samples", primary["paired_samples"]],
                ["R2 correct / 24", primary["left_correct"]],
                ["R3 correct / 24", primary["right_correct"]],
                ["R2 accuracy", pct(primary["left_accuracy"])],
                ["R3 accuracy", pct(primary["right_accuracy"])],
                ["R3 - R2 risk difference", f(primary["right_minus_left"])],
                ["Paired percentile bootstrap 95% CI", ci(primary["paired_bootstrap_95_ci_right_minus_left"])],
                ["Both correct", primary["transitions"]["both_correct"]],
                ["R3 only correct", primary["transitions"]["right_only"]],
                ["R2 only correct", primary["transitions"]["left_only"]],
                ["Both wrong", primary["transitions"]["neither_correct"]],
                ["Discordant pairs", primary["discordant_pairs"]],
                ["Exact two-sided McNemar p", f(primary["mcnemar_exact_two_sided_p"], 6)],
            ],
        ),
        "",
        "The exact McNemar test is computed on the discordant pairs only; the confidence interval is a paired percentile bootstrap over the 24 sample identities (100,000 resamples, seed 20261129). Invalid generations are retained and counted as incorrect in the intention-to-treat analysis.",
    ])


def section_conditions(summary):
    rows = []
    dift = summary.get("dift_reference", {})
    for condition in CONDITIONS:
        item = summary["conditions"][condition]
        rows.append([
            condition,
            item["requests"],
            item["valid"],
            item["invalid"],
            item["correct"],
            pct(item["accuracy_all"]),
            ci(item["accuracy_wilson_95"]),
            pct(item["correct_given_valid"]),
        ])
    rows.append(["DIFT (deterministic reference)", 24, 24, 0, summary.get("dift_correct", 14), pct(summary.get("dift_accuracy", 14 / 24)), ci(summary.get("dift_wilson_95", [])), pct(summary.get("dift_accuracy", 14 / 24))])
    return "\n".join([
        "## Arm-level results",
        "",
        "All 96 requests are scored against the frozen reference answer. Accuracy is over all 24 samples per arm; the valid-only column is diagnostic. Wilson intervals are marginal, not paired.",
        "",
        table(
            ["Arm", "Requests", "Valid", "Invalid", "Correct", "Accuracy (24)", "Wilson 95%", "Accuracy given valid"],
            rows,
        ),
    ])


def section_secondary(summary):
    items = summary["secondary_exploratory"]
    rows = []
    for key in ("R1_vs_R0", "R2_vs_R1", "R3_vs_R1", "R2_vs_DIFT", "R3_vs_DIFT"):
        value = items.get(key)
        if not value:
            continue
        rows.append([
            key.replace("_vs_", " vs "),
            f"{value['left_correct']}/24",
            f"{value['right_correct']}/24",
            f(value["right_minus_left"]),
            ci(value["paired_bootstrap_95_ci_right_minus_left"]),
            value["discordant_pairs"],
            f(value["mcnemar_exact_two_sided_p"], 6),
        ])
    return "\n".join([
        "## Secondary comparisons (exploratory)",
        "",
        "These comparisons are exploratory and were not used to select a primary endpoint. No multiplicity adjustment is applied. A non-significant result is not evidence of equivalence.",
        "",
        table(
            ["Comparison", "Left correct", "Right correct", "Right - left", "Paired 95% CI", "Discordant", "Exact McNemar p"],
            rows,
        ),
    ])


def section_dift(summary):
    rows = []
    for condition in ("R2", "R3"):
        item = summary["dift_correction_degradation"][condition]
        rows.append([
            condition,
            f"{item['corrected_dift_errors']}/10",
            f"{item['corrupted_dift_correct_predictions']}/14",
            item["net_correction"],
            f(item["net_correction_per_24"]),
            f"{item['agreement_with_dift_top1']}/24",
            f"{item['selected_dift_top2']}/24",
            item["recovered_answers_ranked_third_or_fourth"],
        ])
    return "\n".join([
        "## DIFT correction and degradation",
        "",
        "DIFT is correct on 14/24 samples, so 10 errors are available to correct and 14 correct predictions are available to corrupt. The decomposition is (corrected errors - corrupted correct predictions) / 24.",
        "",
        table(
            ["Arm", "Corrected / 10 DIFT errors", "Corrupted / 14 DIFT correct", "Net", "Net / 24", "Agreement with DIFT top-1", "Selected DIFT top-2", "Recovered rank 3/4"],
            rows,
        ),
        "",
        "R2 and R3 reuse the same cached DIFT scores and canonical candidate coordinates. Agreement, top-two selection, and rank recovery describe the VLM output relative to those frozen scores; they do not establish that the VLM used the intended visual or textual evidence.",
    ])


def section_matrix(summary, rows):
    by = matrix(rows)
    lines = [
        "## Per-sample paired matrix",
        "",
        "Each cell is the parsed option and whether it matches the frozen reference (OK) or not (X). INVALID means the generation did not contain a scoreable option. DIFT is the frozen tool-only prediction.",
        "",
        table(
            ["Sample", "Answer", "DIFT", "DIFT correct", "R0", "R1", "R2", "R3"],
            [
                [
                    sample,
                    by[sample]["R0"]["answer"],
                    by[sample]["R0"]["dift_prediction"],
                    "yes" if str(by[sample]["R0"]["dift_correct"]).lower() == "true" else "no",
                    *[cell(by[sample].get(condition)) for condition in CONDITIONS],
                ]
                for sample in sorted(by)
            ],
        ),
    ]
    return "\n".join(lines)


def section_answer_positions(summary):
    rows = []
    for condition in CONDITIONS:
        item = summary["conditions"][condition]
        cells = []
        for label in ("A", "B", "C", "D"):
            value = item["by_answer_position"][label]
            cells.append(f"{value['correct']}/{value['samples']}")
        rows.append([condition, *cells, ", ".join(f"{key}={value}" for key, value in sorted(item["answer_distribution"].items()))])
    return "\n".join([
        "## Answer-position distribution",
        "",
        table(["Arm", "A", "B", "C", "D", "Predicted labels (all requests)"], rows),
    ])


def failure_rows(summary):
    cases = summary.get("dift_cases", {})
    rows = []
    for sample in sorted(cases):
        item = cases[sample]
        arms = item["arms"]
        rows.append([
            sample,
            item["answer"],
            item["dift_prediction"],
            "OK" if item["dift_correct"] else "X",
            f(item["dift_margin"]),
            item["dift_rank"],
            *[
                (arms[c]["label"].strip("()") if arms[c]["valid"] else "INVALID") + (" OK" if arms[c]["correct"] else " X")
                for c in CONDITIONS
            ],
        ])
    return rows


def section_failures(summary, rows):
    rows_out = failure_rows(summary)
    by = matrix(rows)
    unique = []
    for sample in sorted(by):
        r2 = by[sample].get("R2", {}).get("correct_bool")
        r3 = by[sample].get("R3", {}).get("correct_bool")
        if r2 != r3:
            unique.append([sample, by[sample]["R0"]["answer"], by[sample]["R0"]["dift_prediction"], "R2 only" if r2 and not r3 else "R3 only"])
    invalid = [row for row in rows if str(row["valid"]).lower() != "true"]
    detail = []
    for sample in ("brc-sc-03", "brc-sc-14"):
        item = summary["dift_cases"].get(sample)
        if not item:
            continue
        detail.extend([
            "### " + sample,
            "",
            f"Reference answer: {item['answer']}. DIFT prediction: {item['dift_prediction']} (correct: {item['dift_correct']}). Scores: " + ", ".join(f"{k}={v:.6f}" for k, v in item["dift_scores"].items()) + f". Top-second margin: {item['dift_margin']:.6f}; reference rank: {item['dift_rank']}.",
            "",
            table(
                ["Arm", "Raw output", "Parsed", "Correct"],
                [[condition, repr(item["arms"][condition]["raw_text"]), item["arms"][condition]["label"], "yes" if item["arms"][condition]["correct"] else "no"] for condition in CONDITIONS],
            ),
            "",
        ])
    return "\n".join([
        "## Frozen DIFT failures and VLM behavior",
        "",
        "The 10 samples on which the frozen DIFT tool-only answer is wrong are listed below. All arms are shown, so the table also exposes cases where an arm corrected the DIFT error and cases where it did not.",
        "",
        table(["Sample", "Answer", "DIFT pred.", "DIFT correct", "Margin", "Rank", "R0", "R1", "R2", "R3"], rows_out),
        "",
        "## R2/R3 discordant samples",
        "",
        table(["Sample", "Answer", "DIFT", "Discordance"], unique),
        "",
        "## Invalid generations",
        "",
        table(["Request", "Arm", "Raw output"], [[row["request_id"], row["condition"], repr(row["raw_text"])] for row in invalid]) if invalid else "No invalid generations were observed.",
        "",
        "## Required case detail",
        "",
        *detail,
        "The failure record is descriptive. No prompt, parser, representation, or sample was changed after seeing these outputs; no failed request was retried.",
    ])


def section_margins(summary):
    information = summary["margin_analysis"]
    rows = []
    for condition in CONDITIONS:
        item = information["by_condition"][condition]
        rows.append([
            condition,
            f(item["mean_dift_margin_correct"]),
            f(item["mean_dift_margin_incorrect"]),
            f(item["auc_dift_margin_for_vlm_correct"]),
            f(item["spearman_dift_margin_vs_vlm_correct"]["rho"]),
            f(item["spearman_dift_margin_vs_vlm_correct"]["permutation_two_sided_p"], 4),
            f(item["mean_dift_margin_corrected"]),
            f(item["mean_dift_margin_degraded"]),
        ])
    return "\n".join([
        "## Exploratory DIFT-margin analysis",
        "",
        "The DIFT margin is the top score minus the second score on the frozen canonical record. These associations are retrospective and descriptive. No threshold was optimized, selected, or evaluated as a routing policy; no selective-routing follow-up is proposed from this sample.",
        "",
        table(
            ["Arm", "Mean margin | VLM correct", "Mean margin | VLM wrong", "AUC(margin -> correct)", "Spearman rho", "Permutation p", "Mean margin | corrected", "Mean margin | degraded"],
            rows,
        ),
        "",
        information["warning"],
    ])


def section_cost(summary):
    cost = summary["cost"]
    g2 = cost["g2"]
    request = cost["request_accounting"]
    by = cost["by_condition"]
    rows = []
    for condition in CONDITIONS:
        item = by[condition]
        rows.append([
            condition,
            item["requests"],
            f(item["mean_input_tokens"], 1),
            f(item["mean_output_tokens"], 1),
            f(item["mean_visual_tokens"], 1),
            f(item["mean_latency_ms"], 1),
            f(item["median_latency_ms"], 1),
            f(item["p95_latency_ms"], 1),
            f(item["gpu_time_s"], 3),
        ])
    dift = cost["cached_offline_dift"]
    e2e = cost["end_to_end_tool_assisted"]
    return "\n".join([
        "## Request and GPU accounting",
        "",
        table(
            ["Quantity", "Value"],
            [
                ["Authorized requests", request["authorized"]],
                ["Attempted requests", request["attempted"]],
                ["Completed requests", request["completed"]],
                ["Remaining requests", request["remaining"]],
                ["Automatic retries", request["automatic_retries"]],
                ["G2 wall seconds (2 allocated devices)", f(g2["wall_seconds"], 3)],
                ["G2 allocated device-seconds", f(g2["allocated_device_seconds"], 3)],
                ["G2 allocated device-hours", f(g2["allocated_device_hours"], 6)],
                ["G2 budget device-seconds", g2["budget_device_seconds"]],
                ["Within G2 budget", g2["within_budget"]],
                ["G2 GPU active seconds", f(g2["gpu_active_seconds"], 3)],
                ["Model load seconds", f(g2["model_load_seconds"], 3)],
                ["Peak allocated bytes", g2["peak_allocated_bytes"]],
                ["Peak reserved bytes", g2["peak_reserved_bytes"]],
            ],
        ),
        "",
        "## Per-arm model cost",
        "",
        table(
            ["Arm", "Requests", "Mean input tokens", "Mean output tokens", "Mean visual tokens", "Mean latency ms", "Median latency ms", "p95 latency ms", "GPU seconds"],
            rows,
        ),
        "",
        "## Cached DIFT preprocessing",
        "",
        table(
            ["Quantity", "Value"],
            [
                ["DIFT successful GPU wall seconds (G1)", f(dift["dift_gpu_wall_seconds"], 3)],
                ["DIFT allocated device-seconds (G1)", f(dift["allocated_gpu_device_time_seconds"], 3)],
                ["DIFT Kaggle kernel wall seconds (G1)", f(dift["kaggle_kernel_wall_seconds"], 3)],
                ["Per-sample DIFT GPU seconds", f(dift["per_sample_gpu_seconds"], 4)],
                ["Per-sample allocated device-seconds", f(dift["per_sample_allocated_device_seconds"], 4)],
                ["Hypothetical 48-request online recompute GPU seconds", f(dift["hypothetical_online_recompute_48_requests_gpu_seconds"], 3)],
            ],
        ),
        "",
        "The observed R2/R3 model latency excludes DIFT preprocessing: the 24 maps were cached offline from G1. The 48-request online recompute figure is a hypothetical accounting, not an observed cost. No paid GPU, training, or fine-tuning cost exists.",
        "",
        "## End-to-end attribution",
        "",
        table(
            ["Quantity", "Value"],
            [
                ["R2 model-only GPU seconds", f(e2e["R2_model_only_gpu_seconds"], 3)],
                ["R3 model-only GPU seconds", f(e2e["R3_model_only_gpu_seconds"], 3)],
                ["R2 plus cached DIFT amortized GPU seconds", f(e2e["R2_plus_cached_dift_amortized_gpu_seconds"], 3)],
                ["R3 plus cached DIFT amortized GPU seconds", f(e2e["R3_plus_cached_dift_amortized_gpu_seconds"], 3)],
            ],
        ),
        "",
        "The same 24 cached DIFT maps are shared by R2 and R3; the attribution is per 24 tool-assisted samples and is not double-counted per arm.",
    ])


def section_artifacts(args):
    return "\n".join([
        "## Artifacts and provenance",
        "",
        table(
            ["Artifact", "Path or digest"],
            [
                ["Kaggle kernel", args.kernel_url],
                ["Frozen packet", "results/blink_representation_controlled_sc_only_v1/g1_dift_final/"],
                ["Run outputs", args.run_path],
                ["Request manifest SHA-256", "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"],
                ["Approved annotation SHA-256", "f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c"],
                ["Final packet checksums SHA-256", "928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286"],
                ["Model", "Qwen/Qwen2.5-VL-7B-Instruct @ cc594898137f460bfe9f0759e9844b3ce807cfb5"],
                ["Backend", "TRANSFORMERS_FROZEN_QWEN25_VL_NF4 (bitsandbytes NF4, double quant, FP16 compute, SDPA)"],
                ["Source dataset", "tiennamlee/ruleshift-blink-sc-g2-source-v1"],
                ["Model dataset", "tiennamlee/ruleshift-qwen25-vl-7b-cc594898"],
            ],
        ),
        "",
        "The run writes every response before the next request and retains invalid raw text. The frozen packet and the approved annotation were not modified.",
    ])


def write_results(summary, rows, args):
    text = "\n".join([
        "# BLINK SC G2: 96-request controlled representation experiment",
        "",
        "Status: completed single authorized run; 96/96 requests; 0 automatic retries. This report describes what was observed, not a merge decision.",
        "",
        "## Scope and authorization",
        "",
        "The human authorization permits a maximum of 96 real VLM requests, 24 frozen SC samples under R0/R1/R2/R3, the frozen Qwen2.5-VL-7B NF4 backend, free Kaggle T4 execution, and a maximum of 2 allocated GPU device-hours for G2. No training, fine-tuning, paid GPU, prompt tuning, annotation development, DIFT rerun, LLMDet, VS-Bench, RuleShift renderer work, automatic merge, or extra experiment was authorized or performed.",
        "",
        section_conditions(summary),
        "",
        section_primary(summary),
        "",
        section_secondary(summary),
        "",
        section_dift(summary),
        "",
        section_answer_positions(summary),
        "",
        "## Interpretation",
        "",
        "The primary contrast is R3 (two originals plus the compact four-scalar normalized-coordinate program) against R2 (two originals plus the adapted DIFT density overlay). Both arms consume the same frozen canonical record, but they expose different projections: R2 exposes a continuous similarity field, candidate rings, and a dense-peak crosshair across three images; R3 exposes four scalar scores plus normalized coordinates in text across two images. The contrast is therefore representation plus information-access, not a pure representation effect. No causal claim about a learned caption or about DIFT alone is supported.",
        "",
        "R0 is text-only and receives no image pixels even though its frozen prompt mentions two images; R1 receives two originals without a tool artifact. R2's overlay is an adapted DIFT density visualization, not the exact official DIFT artifact. R3's compact program is not a learned caption. These are properties of the frozen packet, not post-hoc changes.",
        "",
        "All 24 samples and all 96 requests are reported, including failures and invalid generations. The sample is small and the run is a single deterministic execution per request; the intervals describe this sample, not a population guarantee.",
        "",
        section_artifacts(args),
        "",
    ])
    (args.docs / "BLINK_SC_G2_RESULTS.md").write_text(text, encoding="utf-8")


def write_paired(summary, rows, args):
    secondary = section_secondary(summary)
    text = "\n".join([
        "# BLINK SC G2: paired analysis",
        "",
        "## Estimand and scoring",
        "",
        "The analysis is paired by the 24 frozen sample identities. The primary estimand is the difference in accuracy between R3 and R2 on the same 24 samples. Correctness is parsed from the raw generation with the frozen parser, then compared with the frozen reference answer. Every request is included; invalid generations count as incorrect in the intention-to-treat analysis. No request was retried, replaced, or dropped.",
        "",
        "The exact two-sided McNemar test uses only the discordant pairs and is valid for the null of equal paired probabilities. The 95% interval is a paired percentile bootstrap over sample identities (100,000 resamples, seed 20261129). Marginal Wilson intervals are shown for context only.",
        "",
        section_primary(summary),
        "",
        secondary,
        "",
        section_matrix(summary, rows),
        "",
        "## Reading the result",
        "",
        "A positive R3 - R2 difference means R3 was more often correct on these 24 samples. The exact McNemar p-value answers only whether the discordant split is compatible with equal paired probabilities; it does not adjust for information access, image count, prompt content, or the adapted overlay. The bootstrap interval is a percentile interval for this sample and is not a equivalence interval. A non-significant result is not evidence that the arms are equivalent, and a significant result would not by itself establish a pure representation effect.",
        "",
        "Secondary comparisons are exploratory. They are reported because the authorization requests them, not because they support a family-wise claim. No multiplicity adjustment, subgroup selection, or threshold optimization was performed.",
        "",
    ])
    (args.docs / "BLINK_SC_G2_PAIRED_ANALYSIS.md").write_text(text, encoding="utf-8")


def write_failure(summary, rows, args):
    text = "\n".join([
        "# BLINK SC G2: failure analysis",
        "",
        "## Scope",
        "",
        "This analysis covers every frozen DIFT failure (10/24), the required cases brc-sc-03 and brc-sc-14, every R2/R3 discordant sample, and every invalid generation. The experiment was not modified in response to any failure. The frozen DIFT labels remain the reference for correction/degradation accounting; they are not evaluator feedback inside the model payload.",
        "",
        section_failures(summary, rows),
        "",
        "## Interpretation boundaries",
        "",
        "A correction means the VLM answer differs from a wrong DIFT answer and matches the reference. A degradation means the VLM answer differs from a correct DIFT answer and is wrong. These are descriptive decompositions, not causal attributions: the VLM may ignore, misread, or reinterpret a representation, and the R2/R3 information access differs.",
        "",
        "The near-tie at brc-sc-14 is a numerical tie in the frozen DIFT scores (margin approximately 0.0004). It should not be interpreted as evidence that a small margin generally predicts failure. The brc-sc-03 case is a qualitative spatial error in DIFT: the reference stern corner is ranked last by DIFT, while the VLM arms may recover it. The case is reported in full rather than removed or reweighted.",
        "",
    ])
    (args.docs / "BLINK_SC_G2_FAILURE_ANALYSIS.md").write_text(text, encoding="utf-8")


def write_cost(summary, rows, args):
    text = "\n".join([
        "# BLINK SC G2: cost analysis",
        "",
        "## Accounting boundary",
        "",
        "This report separates the measured G2 model cost from the cached offline DIFT preprocessing cost inherited from G1. It does not add the same cached DIFT map twice across R2 and R3, and it does not present a hypothetical online recompute as an observed measurement.",
        "",
        section_cost(summary),
        "",
        "## Budget conclusion",
        "",
        "The run used one kernel invocation with two allocated devices, 96 requests, zero automatic retries, and the frozen wall cap of 3,300 seconds. The allocated-device accounting is wall time multiplied by two visible devices, as specified by the G2 authorization. The budget is separate from the unused G1 balance; no G1 device-hours were transferred.",
        "",
        "All 96 responses, including invalid text, are retained. The raw response digest and artifact checksums are in the run output and in the accompanying results report.",
        "",
    ])
    (args.docs / "BLINK_SC_G2_COST_ANALYSIS.md").write_text(text, encoding="utf-8")


def write_decision(summary, args):
    primary = summary["primary_R3_vs_R2"]
    p = primary["mcnemar_exact_two_sided_p"]
    diff = primary["right_minus_left"]
    observed = "R3 higher" if diff > 0 else "R2 higher" if diff < 0 else "tied"
    text = "\n".join([
        "# BLINK SC G2: next decision",
        "",
        "## Decision",
        "",
        "**Do not merge.** The G2 run is a completed, single-seed, 24-sample representation experiment with an information-access asymmetry between R2 and R3. It is not sufficient to authorize a merge, a training run, or a claim that R3 is a superior representation.",
        "",
        "## What the primary comparison showed",
        "",
        table(
            ["Quantity", "Value"],
            [
                ["Observed direction", observed],
                ["R3 - R2 accuracy", f(diff)],
                ["Paired 95% CI", ci(primary["paired_bootstrap_95_ci_right_minus_left"])],
                ["Exact two-sided McNemar p", f(p, 6)],
                ["R3 only correct / R2 only correct", f"{primary['transitions']['right_only']} / {primary['transitions']['left_only']}"],
            ],
        ),
        "",
        "The interval is wide relative to the effect and the sample is small. The exact test is not adjusted for the differing information access, the three-image R2 overlay versus two-image R3 program, or the adapted nature of the R2 overlay. Even a favorable point estimate would not establish a pure representation effect.",
        "",
        "## What would justify a further experiment",
        "",
        "A separate authorization would be required for any follow-up. The minimum scientifically useful follow-up would (1) hold information access constant between the compared representations, or explicitly estimate the effect of the extra R2 field and crosshair, (2) use an independent sample or a pre-specified larger sample, (3) preserve the same frozen backend and parser, and (4) pre-specify the primary contrast and analysis before execution. Prompt tuning, threshold optimization, selective routing, training, and fine-tuning are out of scope and are not recommended from this sample.",
        "",
        "## Current disposition",
        "",
        "Stop the current G2 line at this report. Preserve the frozen packet, the raw responses, and the analysis artifacts. Do not rerun DIFT, do not regenerate representations, and do not merge. If a follow-up is desired, it requires a new human authorization with a new request cap and GPU budget.",
        "",
    ])
    (args.docs / "BLINK_SC_G2_NEXT_DECISION.md").write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--run-path", required=True)
    parser.add_argument("--kernel-url", required=True)
    args = parser.parse_args(argv)
    args.docs.mkdir(parents=True, exist_ok=True)
    summary = read_json(args.analysis / "summary.json")
    rows = load_rows(args.analysis / "per_request.csv")
    write_results(summary, rows, args)
    write_paired(summary, rows, args)
    write_failure(summary, rows, args)
    write_cost(summary, rows, args)
    write_decision(summary, args)
    print(json.dumps({"docs": sorted(path.name for path in args.docs.glob("BLINK_SC_G2_*.md"))}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
