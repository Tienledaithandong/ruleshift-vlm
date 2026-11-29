"""Recompute 7B-vs-3B comparisons from preserved artifacts; no model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruleshift.evaluator import vlm_7b_feasibility as feasibility

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HISTORICAL = REPO_ROOT / "results" / "kaggle_belief_output_v3" / "results" / "vlm_prompt_belief_diagnostic" / "real" / "parsed.jsonl"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=DEFAULT_HISTORICAL)
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    summary = _read_json(run_dir / "summary.json")
    parsed = _read_jsonl(run_dir / "parsed.jsonl")
    plan = feasibility.build_plan()
    baselines = feasibility.baseline_diagnostics(plan)
    historical_rows = feasibility.load_historical_comparators(args.historical)
    old_scores = feasibility.historical_comparator_scores(plan, historical_rows)
    arm_scores = {}
    for arm in feasibility.CAPACITY_ARMS:
        rows = [row for row in parsed if row.get("arm") == arm]
        if len(rows) != 12:
            arm_scores[arm] = {"n": len(rows), "complete": False}
            continue
        arm_scores[arm] = feasibility.score_capacity_arm(rows, plan, arm, baselines=baselines)
        arm_scores[arm]["complete"] = True
    complete = all(arm_scores[arm].get("complete") for arm in feasibility.CAPACITY_ARMS)
    paired = feasibility.paired_capacity_comparison(plan, arm_scores, old_scores) if complete else None
    analysis = {
        "experiment_id": feasibility.EXPERIMENT_ID,
        "synthetic_stub": bool(summary.get("synthetic_stub")),
        "request_accounting": summary.get("request_accounting"),
        "control_gate": summary.get("control_gate"),
        "arms": arm_scores,
        "historical_3b": old_scores,
        "paired_7b_vs_3b": paired,
        "baselines": baselines,
        "primary_capacity_arm": "C2",
        "eligible_arms": [arm for arm in feasibility.CAPACITY_ARMS if arm_scores[arm].get("eligible_for_capacity_followup")],
        "overall_capacity_pass": bool(summary.get("control_gate", {}).get("all_passed") and arm_scores["C2"].get("eligible_for_capacity_followup")),
        "confirmatory": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(analysis, sort_keys=True, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "overall_capacity_pass": analysis["overall_capacity_pass"],
        "eligible_arms": analysis["eligible_arms"],
        "request_accounting": analysis["request_accounting"],
        "control_gate_passed": bool(summary.get("control_gate", {}).get("all_passed")),
        "arms": {arm: {
            "valid_count": arm_scores[arm].get("valid_count"),
            "optimal_action_accuracy_all": arm_scores[arm].get("optimal_action_accuracy_all"),
            "mean_regret_all": arm_scores[arm].get("mean_regret_all"),
            "eligibility": arm_scores[arm].get("eligibility"),
            "action_counts": arm_scores[arm].get("action_counts"),
        } for arm in feasibility.CAPACITY_ARMS},
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
