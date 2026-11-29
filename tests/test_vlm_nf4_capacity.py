"""CPU tests for the matched NF4 design; no model calls."""

from __future__ import annotations

import json

import pytest

from ruleshift.agents.vlm_nf4_backend import StubNF4Backend
from ruleshift.evaluator import vlm_nf4_capacity as nf4
from ruleshift.evaluator import vlm_prompt_belief as historical
from ruleshift.evaluator.vlm_smoke_parser import parse_action


@pytest.fixture(scope="module")
def plan():
    return nf4.build_plan()


def _records(plan, arm, action_for=None):
    rows = []
    for item in plan.arm_requests(arm):
        action = action_for(item) if action_for else item.label.best_action
        rows.append({"request_id": item.request_id, "context_id": item.context_id, "selected_action": action, "valid": True, "fallback": False})
    return rows


def test_plan_is_60_requests_30_per_model(plan):
    assert len(plan.requests) == 60
    assert len(plan.model_requests("3b")) == 30
    assert len(plan.model_requests("7b")) == 30
    assert [item.request_index for item in plan.model_requests("3b")] == list(range(1, 31))
    assert [item.request_index for item in plan.model_requests("7b")] == list(range(1, 31))
    assert len({nf4.cache_key(item) for item in plan.requests}) == 60


def test_controls_are_six_first_two_per_action_and_disjoint(plan):
    for key in nf4.MODEL_KEYS:
        controls = plan.controls(key)
        assert [item.request_id for item in controls] == [f"{nf4.CONTROL_ARM[key]}-0{i}" for i in range(1, 7)]
        assert [item.request_index for item in controls] == [1, 2, 3, 4, 5, 6]
        assert {item.control_action for item in controls} == set(nf4.CONTROL_ACTIONS)
        for action in nf4.CONTROL_ACTIONS:
            assert sum(item.control_action == action for item in controls) == 2
        assert all(item.context is None and item.label is None for item in controls)
        assert all(item.context_id.startswith("nf4-cal") for item in controls)
        assert len({item.context_id for item in controls}) == 6


def test_controls_are_synthetic_not_benchmark_and_not_neutral(plan):
    benchmark_ids = set(nf4.vlm_smoke.BASE_IDS)
    for item in plan.requests:
        if item.phase != "positive_control":
            continue
        assert item.context_id not in benchmark_ids
        assert item.public_payload["synthetic_control"] is True
        assert item.prompt.endswith(nf4.CONTROL_PROMPT_FOOTER.format(action=item.control_action))
        assert historical.NEUTRAL_FOOTER not in item.prompt
        assert "posterior" not in item.prompt.lower()


def test_control_prompts_have_independent_inputs(plan):
    prompts = [item.prompt for item in plan.requests if item.phase == "positive_control"]
    assert len(prompts) == 12
    assert len(set(prompts)) == 12
    for key in nf4.MODEL_KEYS:
        model_prompts = [item.prompt for item in plan.controls(key)]
        assert len(set(model_prompts)) == 6
        assert all(("nf4-cal7-" in item.context_id) == (key == "7b") for item in plan.controls(key))
    for action in nf4.CONTROL_ACTIONS:
        assert sum(item.control_action == action for item in plan.requests if item.phase == "positive_control") == 4


def test_benchmark_prompts_are_exact_historical_b2_b4(plan):
    old = historical.build_plan()
    expected = {
        "Q1": {item.context_id: item.prompt for item in old.arm_requests("B2")},
        "Q2": {item.context_id: item.prompt for item in old.arm_requests("B4")},
        "Q3": {item.context_id: item.prompt for item in old.arm_requests("B2")},
        "Q4": {item.context_id: item.prompt for item in old.arm_requests("B4")},
    }
    for arm, prompts in expected.items():
        for item in plan.arm_requests(arm):
            assert item.prompt == prompts[item.context_id]
            assert historical.NEUTRAL_FOOTER in item.prompt
            assert item.public_payload.get("context_id") in (None, item.context_id)
    assert {item.arm for item in plan.model_requests("3b") if item.phase == "benchmark"} == {"Q1", "Q2"}
    assert {item.arm for item in plan.model_requests("7b") if item.phase == "benchmark"} == {"Q3", "Q4"}


def test_quantization_contract_is_exact():
    q = nf4.quantization_payload()
    assert q["load_in_4bit"] is True
    assert q["bnb_4bit_quant_type"] == "nf4"
    assert q["bnb_4bit_use_double_quant"] is True
    assert q["bnb_4bit_compute_dtype"] == "float16"
    assert q["non_quantized_dtype"] == "float16"
    assert q["offload"] is None
    assert q["fine_tuning"] is False
    assert q["quantization_aware_training"] is False


def test_cache_key_contains_identity_and_quantization(plan):
    item = plan.arm_requests("Q1")[0]
    stripped = nf4.quantization_payload()
    assert nf4.cache_key(item) != nf4.sha256_json({
        "cache_schema": "vlm-nf4-cache-v1",
        "model_id": item.model_id,
        "revision": item.revision,
        "quantization": {},
        "prompt_sha256": nf4.sha256_text(item.prompt),
        "available_actions": list(item.feasible_actions()),
        "max_new_tokens": nf4.MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": nf4.DECODING_SEED,
    })
    assert stripped == nf4.quantization_payload()
    assert item.input_mode == "text"
    assert nf4.make_model_request(item).image is None


def test_control_gate_requires_all_six_exact(plan):
    good = [
        {"request_id": item.request_id, "selected_action": item.control_action, "valid": True, "fallback": False}
        for item in plan.controls("3b")
    ]
    gate = nf4.control_outcomes(good, plan, "3b")
    assert gate["all_passed"] is True
    assert gate["passed_count"] == 6
    bad = [dict(row) for row in good]
    bad[0]["selected_action"] = "PROBE_BLUE" if bad[0]["selected_action"] == "COMMIT" else "COMMIT"
    assert nf4.control_outcomes(bad, plan, "3b")["all_passed"] is False
    invalid = [dict(row) for row in good]
    invalid[1]["valid"] = False
    assert nf4.control_outcomes(invalid, plan, "3b")["all_passed"] is False


def test_perfect_arm_is_eligible(plan):
    result = nf4.score_arm(_records(plan, "Q1"), plan, "Q1")
    assert result["complete"] is True
    assert result["valid_count"] == 12
    assert result["optimal_count"] == 12
    assert result["mean_regret_all"] == 0.0
    assert result["eligible_for_capacity_followup"] is True


def test_constant_commit_arm_is_not_eligible(plan):
    result = nf4.score_arm(_records(plan, "Q2", lambda _item: "COMMIT"), plan, "Q2")
    assert result["valid_count"] == 12
    assert result["distinct_valid_actions"] == ["COMMIT"]
    assert result["eligibility"]["non_constant"] is False
    assert result["eligible_for_capacity_followup"] is False


def test_invalid_rows_reduce_eligibility(plan):
    rows = _records(plan, "Q1")
    for row in rows[:2]:
        row["valid"] = False
    result = nf4.score_arm(rows, plan, "Q1")
    assert result["valid_count"] == 10
    assert result["eligibility"]["valid_at_least_11"] is False
    assert result["eligible_for_capacity_followup"] is False


def test_paired_comparison_is_descriptive_only(plan):
    left = _records(plan, "Q2")
    right = _records(plan, "Q4")
    result = nf4.paired_comparison(left, right, plan, "Q2", "Q4")
    assert result["n_pairs"] == 12
    assert result["confirmatory_p_value"] is None
    assert "descriptive" in result["interpretation"]


def test_stub_cycles_valid_actions_and_controls(plan):
    backend = StubNF4Backend("3b")
    controls = {item.prompt: item.control_action for item in plan.controls("3b")}
    backend.register_controls(controls)
    actions = []
    for item in plan.requests[6:18]:
        request = nf4.make_model_request(item)
        response = backend.generate(request)
        parsed = parse_action(response.text, item.feasible_actions())
        assert parsed.valid is True
        assert parsed.fallback is False
        actions.append(parsed.selected_action)
    assert len(set(actions)) >= 2
    control_item = plan.controls("3b")[0]
    control_response = backend.generate(nf4.make_model_request(control_item))
    assert json.loads(control_response.text)["selected_action"] == control_item.control_action

