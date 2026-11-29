"""CPU tests for the 7B capacity feasibility design; no model calls."""

from __future__ import annotations

import json

import pytest

from ruleshift.agents.vlm_7b_backend import Stub7BBackend
from ruleshift.evaluator import vlm_7b_feasibility as feasibility
from ruleshift.evaluator import vlm_prompt_belief as historical
from ruleshift.evaluator.vlm_smoke_parser import parse_action


@pytest.fixture(scope="module")
def plan():
    return feasibility.build_plan()


def _perfect_records(plan, arm):
    return [
        {
            "request_id": item.request_id,
            "context_id": item.context_id,
            "selected_action": item.label.best_action,
            "valid": True,
            "fallback": False,
        }
        for item in plan.arm_requests(arm)
    ]


def test_plan_has_30_requests_and_six_controls_first(plan):
    assert len(plan.requests) == 30
    assert len(plan.controls) == 6
    assert [item.request_id for item in plan.requests[:6]] == [f"P-{i:02d}" for i in range(1, 7)]
    assert all(item.phase == "positive_control" for item in plan.requests[:6])
    assert {item.arm for item in plan.requests[6:]} == {"C1", "C2"}


def test_each_action_has_two_controls(plan):
    for action in feasibility.CONTROL_ACTIONS:
        rows = [item for item in plan.controls if item.control_action == action]
        assert len(rows) == 2
        assert all(action in item.context.feasible_actions() for item in rows)


def test_control_prompts_are_explicit_and_not_neutral(plan):
    for item in plan.controls:
        assert item.prompt.endswith(feasibility.CONTROL_PROMPT_FOOTER.format(action=item.control_action))
        assert historical.NEUTRAL_FOOTER not in item.prompt
        assert item.control_action in item.prompt.splitlines()[-1]


def test_capacity_prompts_match_historical_b2_b4(plan):
    old = historical.build_plan()
    old_c1 = {item.context_id: item.prompt for item in old.arm_requests("B2")}
    old_c2 = {item.context_id: item.prompt for item in old.arm_requests("B4")}
    for item in plan.arm_requests("C1"):
        assert item.prompt == old_c1[item.context_id]
        assert "posterior" not in item.public_payload
    for item in plan.arm_requests("C2"):
        assert item.prompt == old_c2[item.context_id]
        assert "posterior" in item.public_payload


def test_control_gate_requires_all_six_exact(plan):
    good = [
        {"request_id": item.request_id, "selected_action": item.control_action, "valid": True, "fallback": False}
        for item in plan.controls
    ]
    assert feasibility.control_outcomes(good, plan)["all_passed"] is True
    bad = [dict(row) for row in good]
    bad[0]["selected_action"] = "PROBE_BLUE" if bad[0]["selected_action"] != "PROBE_BLUE" else "COMMIT"
    outcome = feasibility.control_outcomes(bad, plan)
    assert outcome["all_passed"] is False
    assert outcome["passed_count"] == 5


def test_control_gate_missing_row_fails(plan):
    rows = [
        {"request_id": item.request_id, "selected_action": item.control_action, "valid": True, "fallback": False}
        for item in plan.controls[:-1]
    ]
    outcome = feasibility.control_outcomes(rows, plan)
    assert outcome["all_passed"] is False
    assert outcome["n"] == 6


def test_perfect_actions_pass_eligibility(plan):
    baselines = feasibility.baseline_diagnostics(plan)
    summary = feasibility.score_capacity_arm(_perfect_records(plan, "C1"), plan, "C1", baselines=baselines)
    assert summary["valid_count"] == 12
    assert summary["optimal_action_accuracy_all"] == 1.0
    assert all(summary["eligibility"].values())


def test_constant_commit_fails_eligibility(plan):
    rows = [
        {"request_id": item.request_id, "context_id": item.context_id, "selected_action": "COMMIT", "valid": True, "fallback": False}
        for item in plan.arm_requests("C2")
    ]
    baselines = feasibility.baseline_diagnostics(plan)
    summary = feasibility.score_capacity_arm(rows, plan, "C2", baselines=baselines)
    assert summary["eligibility"]["non_constant"] is False
    assert summary["eligibility"]["optimal_at_least_8"] is False
    assert summary["eligible_for_capacity_followup"] is False


def test_stub_can_satisfy_the_control_gate(plan):
    backend = Stub7BBackend()
    backend.register_controls({item.prompt: str(item.control_action) for item in plan.controls})
    records = []
    for item in plan.controls:
        response = backend.generate(feasibility.make_model_request(item))
        parsed = parse_action(response.text, item.context.feasible_actions())
        records.append({
            "request_id": item.request_id,
            "selected_action": parsed.selected_action,
            "valid": parsed.valid,
            "fallback": parsed.fallback,
        })
    assert feasibility.control_outcomes(records, plan)["all_passed"] is True


def test_analysis_plan_is_not_confirmatory():
    payload = feasibility.analysis_plan_payload()
    assert payload["confirmatory"] is False
    assert payload["eligibility_per_arm"]["valid_min"] == 11
    assert payload["eligibility_per_arm"]["optimal_min"] == 8
    assert payload["request_cap"] == 30
