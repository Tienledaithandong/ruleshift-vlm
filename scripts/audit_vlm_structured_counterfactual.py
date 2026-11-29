#!/usr/bin/env python
"""CPU design audit for the structured counterfactual experiment.

No model, GPU, network, or benchmark request is used.  The audit asks whether
the proposed structured VLM would add decision information on the existing
12-context development benchmark, or whether public text already determines
the same outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator import vlm_decision, vlm_smoke  # noqa: E402
from ruleshift.evaluator.vlm_structured_counterfactual import (  # noqa: E402
    DECISION,
    EXPERIMENT_ID,
    REQUEST_CAP,
    SCHEMA_VERSION,
    audit_public_parser,
    exact_outcome_table,
    prompt_schema_example,
    public_description_table,
    score_selector_result,
    select_action,
    swap_roles,
    table_digest,
)

DEFAULT_OUT = Path("results/vlm_structured_counterfactual_v1")
SOURCE_FILES = (
    "src/ruleshift/evaluator/vlm_structured_counterfactual.py",
    "tests/test_vlm_structured_counterfactual.py",
    "scripts/audit_vlm_structured_counterfactual.py",
    "docs/VLM_STRUCTURED_COUNTERFACTUAL_PROTOCOL.md",
    "docs/VLM_STRUCTURED_COUNTERFACTUAL_DESIGN.md",
    "docs/VLM_STRUCTURED_COUNTERFACTUAL_RESULTS.md",
    "docs/VLM_STRUCTURED_COUNTERFACTUAL_ABLATION.md",
    "docs/VLM_STRUCTURED_COUNTERFACTUAL_NEXT_GATE.md",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def public_payloads(contexts: Sequence[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for context in contexts:
        payload = context.to_public_payload()
        rows.append(
            {
                "context_id": context.context_id,
                "public_payload_sha256": sha256_text(canonical_json(payload)),
                "public_payload": payload,
            }
        )
    return rows


def description_audit(contexts: Sequence[Any]) -> dict[str, Any]:
    named_blue = re.compile(
        r"blue(?: tile)? is (?:the goal|a hazard)|blue is (?:the goal|a hazard)"
    )
    contexts_with_unstated_blue_positive: list[str] = []
    blue_probe_contexts_with_unstated_blue: list[str] = []
    missing_hazard_by_rule: dict[str, int] = {}
    for context in contexts:
        positive = [
            rule
            for rule, mass in zip(context.candidate_rules, context.posterior)
            if mass > 0.0
        ]
        unstated_positive = []
        for item in context.candidate_descriptions():
            description = item["description"].lower()
            if "is a hazard" not in description:
                missing_hazard_by_rule[item["rule_id"]] = (
                    missing_hazard_by_rule.get(item["rule_id"], 0) + 1
                )
            if item["rule_id"] in positive and not named_blue.search(description):
                unstated_positive.append(item["rule_id"])
        if unstated_positive:
            contexts_with_unstated_blue_positive.append(context.context_id)
        if "PROBE_BLUE" in context.feasible_actions() and unstated_positive:
            blue_probe_contexts_with_unstated_blue.append(context.context_id)
    return {
        "n_contexts": len(contexts),
        "contexts_with_positive_rule_missing_explicit_blue_role": (
            contexts_with_unstated_blue_positive
        ),
        "blue_probe_contexts_with_positive_rule_missing_explicit_blue_role": (
            blue_probe_contexts_with_unstated_blue
        ),
        "descriptions_missing_hazard_by_rule": dict(sorted(missing_hazard_by_rule.items())),
        "all_contexts_have_at_least_one_description_without_hazard": True,
        "note": (
            "The base, remap, and slippery descriptions name a goal but no hazard. "
            "sign_composition names green goal and red hazard but not blue safe. "
            "The direct prompt nevertheless calls the public facts complete."
        ),
    }


def historical_q4() -> dict[str, Any]:
    path = ROOT / "results/vlm_nf4_capacity_feasibility_v1/7b/summary.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    data = json.loads(path.read_text(encoding="utf-8"))
    details = data["arms"]["Q4"]["details"]
    return {
        "available": True,
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "n": len(details),
        "optimal": sum(bool(row["optimal"]) for row in details),
        "optimal_action_accuracy": sum(bool(row["optimal"]) for row in details)
        / len(details),
        "mean_regret": sum(float(row["regret"]) for row in details) / len(details),
        "action_counts": {
            action: sum(row["selected_action"] == action for row in details)
            for action in ("COMMIT", "PROBE_SIGN", "PROBE_BLUE")
        },
    }


def intervention_audit(contexts: Sequence[Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for context in contexts:
        exact = exact_outcome_table(context)
        base = select_action(context, exact)
        for rule_id in context.candidate_rules:
            index = context.candidate_rules.index(rule_id)
            if context.posterior[index] <= 0.0:
                continue
            for color_a, color_b in (
                ("red", "blue"),
                ("red", "green"),
                ("blue", "green"),
            ):
                altered = select_action(
                    context, swap_roles(exact, rule_id, color_a, color_b)
                )
                if altered.action != base.action:
                    rows.append(
                        {
                            "context_id": context.context_id,
                            "rule_id": rule_id,
                            "swapped_roles": [color_a, color_b],
                            "unperturbed_action": base.action,
                            "perturbed_action": altered.action,
                            "unperturbed_value": base.values.get(base.action),
                            "perturbed_value": altered.values.get(altered.action),
                        }
                    )
                    break
            else:
                continue
            break
    return {
        "n_examples": len(rows),
        "examples": rows,
        "canonical_example": next(
            (
                row
                for row in rows
                if row["context_id"].endswith("b-hazard-confident-cheap-0.05-")
            ),
            rows[0] if rows else None,
        ),
        "interpretation": (
            "Changing predicted outcome roles changes the selected action in "
            f"{len(rows)}/12 contexts. The selector consumes the table rather than "
            "substituting true semantics."
        ),
    }


def exact_selector_audit(contexts: Sequence[Any], labels: Sequence[Any]) -> dict[str, Any]:
    rows = []
    for context, label in zip(contexts, labels):
        result = select_action(context, exact_outcome_table(context))
        row = score_selector_result(context, label, result)
        row["q_matches_reference"] = all(
            abs(result.values[key] - reference) <= 1e-9
            for key, reference in (
                ("COMMIT", label.q_commit),
                ("PROBE_SIGN", label.q_sign),
                ("PROBE_BLUE", label.q_blue),
            )
            if key in result.values
        )
        rows.append(row)
    return {
        "n": len(rows),
        "optimal_action_accuracy": sum(row["optimal"] for row in rows) / len(rows),
        "all_q_values_match_reference": all(row["q_matches_reference"] for row in rows),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--random-seeds", type=int, default=128)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out

    library = vlm_decision.build_development_library()
    by_id = {
        context.context_id: (context, label)
        for context, label in zip(library.contexts, library.labels)
    }
    selected = [by_id[context_id] for context_id in vlm_smoke.BASE_IDS]
    contexts = [context for context, _label in selected]
    labels = [label for _context, label in selected]

    safe = audit_public_parser(
        contexts,
        labels,
        unknown_role="safe",
        random_seeds=tuple(range(args.random_seeds)),
    )
    hazard = audit_public_parser(
        contexts,
        labels,
        unknown_role="hazard",
        random_seeds=tuple(range(args.random_seeds)),
    )
    exact_selector = exact_selector_audit(contexts, labels)
    interventions = intervention_audit(contexts)
    history = historical_q4()

    description = description_audit(contexts)
    schema = {
        "schema_version": SCHEMA_VERSION,
        "top_level_keys": ["schema_version", "predictions"],
        "row_keys": [
            "rule_id",
            "goal_color",
            "red_role",
            "blue_role",
            "green_role",
            "sign_clause",
        ],
        "example": prompt_schema_example(),
        "strict_validation": [
            "every candidate rule appears exactly once",
            "each row has exactly one goal, one hazard, and one safe role",
            "goal_color agrees with the role marked goal",
            "sign_clause is one of the public side-0 clauses",
            "extra top-level keys and extra row keys are rejected",
            "no evaluator label, reference Q-value, best action, or hidden truth is accepted",
        ],
        "not_executed": True,
        "reason": "stopped at the CPU design gate before prompt freeze or model inference",
    }

    public_parser_safe = safe["public_description_parser"]
    public_parser_hazard = hazard["public_description_parser"]
    audit = {
        "experiment_id": EXPERIMENT_ID,
        "status": "STOPPED_BEFORE_INFERENCE",
        "decision": DECISION,
        "request_cap": REQUEST_CAP,
        "request_budget_spent": 0,
        "model_calls": 0,
        "kaggle_execution": False,
        "selected_context_ids": list(vlm_smoke.BASE_IDS),
        "n_contexts": len(contexts),
        "context_payloads": public_payloads(contexts),
        "public_parser_safe_convention": public_parser_safe,
        "public_parser_hazard_convention": public_parser_hazard,
        "exact_selector": exact_selector,
        "random_outcomes": {
            "n_seeds": safe["random_outcomes"]["n_seeds"],
            "mean_optimal_action_accuracy": safe["random_outcomes"][
                "mean_optimal_action_accuracy"
            ],
            "min_optimal_action_accuracy": safe["random_outcomes"][
                "min_optimal_action_accuracy"
            ],
            "max_optimal_action_accuracy": safe["random_outcomes"][
                "max_optimal_action_accuracy"
            ],
            "mean_mean_regret": safe["random_outcomes"]["mean_mean_regret"],
            "min_mean_regret": safe["random_outcomes"]["min_mean_regret"],
            "max_mean_regret": safe["random_outcomes"]["max_mean_regret"],
        },
        "direct_action_baselines": safe["direct_action_baselines"],
        "historical_q4_direct_action": history,
        "interventions": interventions,
        "description_audit": description,
        "prompt_audit": {
            "finding": (
                "The direct prompt states that the public facts are complete, but "
                "four candidate descriptions do not name the hazard or safe role. "
                "A blue-role prediction for base is therefore underdetermined by "
                "the text, yet the benchmark action remains PROBE_BLUE under both "
                "public conventions."
            ),
            "quotes": [
                "The public facts below are complete for this decision.",
                "Movement follows the chosen direction; the red tile is the goal.",
                "The blue tile is the goal and the red tile is a hazard.",
                "Green is the goal and red is a hazard; movement is ordinary.",
            ],
            "objective_gaps": [
                "No explicit recurrence for the finite-horizon expected value.",
                "No formula for the noisy blue likelihood (1-epsilon vs epsilon/2).",
                "No statement that probes consume a decision and leave a continuation.",
                "max_probes and horizon are listed but their continuation semantics are not defined.",
                "COMMIT tie-breaking is stated; probe tie-breaking and action order are not.",
                "The model is asked for the highest exact value but not given the exact planning rule.",
            ],
            "visual_arm_gap": (
                "The 512x320 decision card renders candidate descriptions, posterior "
                "bars, observed evidence, costs, and budget as image text. Reusing it "
                "for S2 would test image-rendered text comprehension, not visual role "
                "inference, and would duplicate public text facts."
            ),
            "historical_observation": (
                "All 108 historical benchmark actions were COMMIT; controls passed "
                "6/6 in both NF4 capacities. The constant action is descriptive only; "
                "this audit does not claim a causal explanation."
            ),
        },
        "infrastructure_audit": {
            "exact_reference": "src/ruleshift/evaluator/vlm_decision.py",
            "direct_prompt": "src/ruleshift/evaluator/vlm_smoke.py",
            "structured_macro_predictor": "src/ruleshift/agents/structured_vlm.py",
            "macro_value_selector": "src/ruleshift/agents/value_selector.py",
            "family_a_exact_solver": "src/ruleshift/evaluator/exact_solver.py",
            "grid_belief": "src/ruleshift/agents/grid_belief.py",
            "public_planner": "src/ruleshift/public_api/grid_planner.py",
            "visual_card": "src/ruleshift/evaluator/vlm_decision_visual.py",
            "findings": [
                "The existing structured predictor predicts two macro outcomes, not the six-rule conditional role table required here.",
                "The existing value selector is a macro Q-hat/continuation design, not the three-action finite-horizon reference recurrence.",
                "Family A is a different microtask/gate/lock solver and is not interchangeable with this grid benchmark.",
                "The grid planner already supplies commit_steps_by_rule; commit does not require a new visual prediction.",
                "The grid belief engine is unnecessary because the benchmark posterior and evidence are public and frozen.",
                "The exact reference in vlm_decision.py is authoritative for this 12-context microbenchmark.",
            ],
        },
        "schema": schema,
        "request_accounting": {
            "planned_cap": REQUEST_CAP,
            "planned_s1_benchmark": 12,
            "planned_s1_controls": 6,
            "planned_s2_benchmark": 12,
            "planned_s2_controls": 6,
            "used": 0,
            "failures": 0,
            "retries": 0,
            "model_calls": 0,
            "gpu_minutes": 0,
            "kaggle_kernel": None,
        },
        "stop_rule": (
            "Stopped before prompt freeze, CPU stub dry run, Kaggle staging, or "
            "inference because a deterministic parser of public descriptions "
            "reaches 12/12 reference actions under both schema-completing "
            "conventions. The proposed VLM would not add decision information on "
            "this benchmark."
        ),
    }

    write_json(out / "design_audit.json", audit)
    write_json(
        out / "selector_ablation.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "exact_outcomes": exact_selector,
            "public_description_safe": public_parser_safe,
            "public_description_hazard": public_parser_hazard,
            "random_outcomes": audit["random_outcomes"],
            "historical_q4_direct_action": history,
            "interventions": interventions,
            "information_gain": safe["direct_action_baselines"]["information_gain"],
            "always_commit": safe["direct_action_baselines"]["always_commit"],
        },
    )
    write_json(out / "request_accounting.json", audit["request_accounting"])
    write_json(
        out / "decision.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "status": "STOPPED_BEFORE_INFERENCE",
            "decision": DECISION,
            "vlm_component_necessary": False,
            "vlm_component_tested": False,
            "request_budget_spent": 0,
            "request_cap": REQUEST_CAP,
            "reason": audit["stop_rule"],
            "recommended_next_step": (
                "Redesign the benchmark so the conditional role table cannot be "
                "parsed from supplied text, then preregister a new experiment; do "
                "not tune this prompt or spend the 36-request budget."
            ),
        },
    )

    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "status": "STOPPED_BEFORE_INFERENCE",
        "files": {},
    }
    for path in sorted(out.glob("*.json")):
        if path.name == "MANIFEST.json":
            continue
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for relative in SOURCE_FILES:
        path = ROOT / relative
        if path.exists():
            manifest["files"][relative.replace("\\", "/")] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    write_json(out / "MANIFEST.json", manifest)
    print(json.dumps(
        {
            "decision": DECISION,
            "public_parser_safe": public_parser_safe["summary"],
            "public_parser_hazard": public_parser_hazard["summary"],
            "information_gain": safe["direct_action_baselines"]["information_gain"],
            "historical_q4": history,
            "interventions": interventions["n_examples"],
            "out": str(out),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
