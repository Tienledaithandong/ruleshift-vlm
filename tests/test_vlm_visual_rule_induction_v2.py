"""CPU-only tests for RuleShift-VLM v2.

No test imports torch/transformers or sends a request.
"""

from __future__ import annotations

import json

import pytest

from ruleshift.evaluator import vlm_visual_cv as cv
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    ASSIGNMENT_A,
    CANDIDATE_IDS,
    CONTROL_ASSIGNMENT,
    PAIR_SPECS,
    REQUEST_CAP,
    PredictionTable,
    RulePrediction,
    VisualPrediction,
    _selector_table_for_specs,
    artifact_digest,
    build_base_contexts,
    build_bundle,
    build_controls,
    canonical_json,
    parse_visual_prediction,
    random_visual_prediction,
    visual_selector,
)
from ruleshift.evaluator.vlm_visual_audit import (
    check_leakage,
    evaluate_baselines,
    information_gain_action,
)


@pytest.fixture(scope="module")
def bundle():
    return build_bundle()


@pytest.fixture(scope="module")
def baselines(bundle):
    return evaluate_baselines(bundle)


def test_base_context_counts(bundle):
    assert len(bundle.contexts) == 24
    assert len(bundle.controls) == 12
    assert len(bundle.requests) == REQUEST_CAP
    assert len({context.pair_id for context in bundle.contexts}) == 12


def test_pairs_have_matched_nonimage_inputs(bundle):
    for pair in PAIR_SPECS:
        members = sorted(
            [context for context in bundle.contexts if context.pair_id == pair.pair_id],
            key=lambda context: context.slot,
        )
        assert len(members) == 2
        assert members[0].public_sha256 == members[1].public_sha256
        assert members[0].prompt_sha256 == members[1].prompt_sha256
        assert canonical_json(members[0].public_payload) == canonical_json(
            members[1].public_payload
        )


def test_pairs_have_disjoint_pure_actions(bundle):
    for pair in PAIR_SPECS:
        members = sorted(
            [context for context in bundle.contexts if context.pair_id == pair.pair_id],
            key=lambda context: context.slot,
        )
        left, right = members
        assert left.reference.optimal_actions == ("COMMIT",)
        assert right.reference.optimal_actions == (pair.probe_action,)
        assert not set(left.reference.optimal_actions) & set(right.reference.optimal_actions)


def test_pair_images_differ_and_prompts_match(bundle):
    by_context = {request.context_id: request for request in bundle.requests}
    for pair in PAIR_SPECS:
        left = by_context[pair.pair_id + "-a"]
        right = by_context[pair.pair_id + "-b"]
        assert left.image_sha256 != right.image_sha256
        assert left.prompt_sha256 == right.prompt_sha256


def test_expected_exact_values(bundle):
    by_id = {context.context_id: context for context in bundle.contexts}
    first_a = by_id["v2-pair-01-a"].reference
    first_b = by_id["v2-pair-01-b"].reference
    assert first_a.action == "COMMIT"
    assert first_b.action == "PROBE_SIGN"
    assert first_a.values["COMMIT"] == pytest.approx(9.9)
    assert first_b.values["PROBE_SIGN"] == pytest.approx(8.9125)
    assert first_a.margin == pytest.approx(1.0)
    assert first_b.margin == pytest.approx(2.0125)


def test_all_actions_are_used_and_not_forced(bundle):
    actions = [context.reference.action for context in bundle.contexts]
    assert set(actions) == {"COMMIT", "PROBE_SIGN", "PROBE_BLUE"}
    assert actions.count("COMMIT") == 12
    assert actions.count("PROBE_SIGN") == 6
    assert actions.count("PROBE_BLUE") == 6
    for context in bundle.contexts:
        assert len(context.selector_context.feasible_actions()) >= 2


def test_independent_recurrence_matches_selector(bundle):
    for context in bundle.all_contexts:
        assert set(context.reference.values) == set(context.reference.recurrence_values)
        for action, value in context.reference.values.items():
            assert value == pytest.approx(context.reference.recurrence_values[action])
            assert value == pytest.approx(context.reference.selector_values[action])


def test_oracle_prediction_reproduces_reference(bundle):
    for context in bundle.all_contexts:
        result = visual_selector(context.selector_context, context.oracle_prediction())
        assert result.valid
        assert result.action == context.reference.action
        for action, value in result.values.items():
            assert value == pytest.approx(context.reference.values[action])


def test_cv_parser_recovers_every_table(bundle):
    for context in bundle.all_contexts:
        prediction = cv.parse_visual_image(bundle.images[context.context_id])
        score = cv.compare_prediction(prediction, context.oracle_prediction())
        assert score.exact_tables == 1
        assert score.exact_rows == 6
        assert score.candidate_fields == 24
        assert score.movement_fields == 6
        assert score.sign_fields == 6


def test_positive_controls_change_action_and_nuisance_controls_preserve(bundle):
    sources = {context.context_id: context for context in bundle.contexts}
    positives = [context for context in bundle.controls if context.kind == "positive_control"]
    nuisances = [context for context in bundle.controls if context.kind == "nuisance_control"]
    assert len(positives) == 6
    assert len(nuisances) == 6
    for control in positives:
        source = sources[control.source_context_id]
        assert control.reference.action != source.reference.action
        assert control.reference.action in ("PROBE_SIGN", "PROBE_BLUE")
    for control in nuisances:
        source = sources[control.source_context_id]
        assert control.reference.action == source.reference.action
        assert control.exact_table.as_payload() == source.exact_table.as_payload()
        assert bundle.images[control.context_id].tobytes() != bundle.images[source.context_id].tobytes()


def test_public_payload_has_no_hidden_fields(bundle):
    forbidden = {
        "context_id",
        "pair_id",
        "source_context_id",
        "reference",
        "exact_table",
        "slot_to_rule",
        "latent_rule",
        "commit_steps",
        "candidate_rules",
        "rule_id",
        "action",
        "optimal_actions",
        "values",
        "request_id",
        "cache_key",
        "image_sha256",
        "expected_action",
    }
    for context in bundle.all_contexts:
        assert not forbidden & set(context.public_payload)
        assert "candidate_slots" in context.public_payload
        assert "posterior" in context.public_payload
        assert "feasible_actions" in context.public_payload
        assert context.as_public_manifest_row()["kind"] == "query"


def test_prompt_does_not_name_hidden_rules_or_descriptions(bundle):
    hidden = ["base", "remap_swap", "remap_rotate", "hazard_goal_swap", "sign_composition"]
    descriptions = [
        "Movement follows the chosen direction; the red tile is the goal.",
        "Up/down and left/right are swapped; the red tile is the goal.",
        "Movement is rotated clockwise; the red tile is the goal.",
        "Movement often slips and may slide two cells; red is the goal.",
        "The blue tile is the goal and the red tile is a hazard.",
        "Green is the goal and red is a hazard; movement is ordinary.",
    ]
    for context in bundle.all_contexts:
        prompt = context.prompt
        for token in hidden:
            assert token not in prompt
        for description in descriptions:
            assert description not in prompt
        assert "schema_version" in prompt
        assert "candidate_id" in prompt


def test_leakage_audit_passes(bundle):
    result = check_leakage(bundle)
    assert result["passed"]
    assert not result["forbidden_public_key_hits"]
    assert not result["prompt_hidden_name_hits"]
    assert not result["prompt_rule_description_hits"]
    assert not result["filename_rule_name_hits"]
    assert not result["image_metadata_rule_name_hits"]


def test_image_metadata_is_empty_or_harmless(bundle):
    for request in bundle.requests:
        text = canonical_json({key: str(value) for key, value in request.image.info.items()})
        for token in ("base", "remap_swap", "remap_rotate", "hazard_goal_swap", "sign_composition"):
            assert token not in text


def test_request_manifest_counts_and_cache_identity(bundle):
    assert len(bundle.requests) == 36
    kinds = {}
    for request in bundle.requests:
        kinds[request.kind] = kinds.get(request.kind, 0) + 1
        row = request.as_manifest_row()
        assert row["authorized"] is False
        assert "source_context_id" not in row
    assert kinds == {"query": 24, "positive_control": 6, "nuisance_control": 6}
    assert len({request.cache_key for request in bundle.requests}) == 36
    assert len({request.image_sha256 for request in bundle.requests}) <= 24


def test_text_only_ceiling_and_oracle(baselines):
    text = baselines["text_only_blind"]
    oracle = baselines["oracle"]
    public_ig = baselines["information_gain_public"]
    assert text["decision_accuracy"] == pytest.approx(0.5)
    assert text["paired_decision_accuracy"] == pytest.approx(0.5)
    assert public_ig["decision_accuracy"] == pytest.approx(0.5)
    assert oracle["decision_accuracy"] == 1.0
    assert oracle["mean_regret"] == pytest.approx(0.0)


def test_cv_baseline_and_random_validity(baselines):
    assert baselines["cv"]["exact_table_accuracy"] == 1.0
    assert baselines["cv"]["decision_accuracy"] == 1.0
    assert baselines["cv"]["mean_regret"] == pytest.approx(0.0)
    assert baselines["random"]["valid_predictions"] == 24
    assert baselines["random"]["decision_accuracy"] < 0.5


def test_information_gain_oracle_is_exact_on_this_design(bundle):
    for context in bundle.contexts:
        selector_table = _selector_table_for_specs(context.selector_context, context.candidate_specs)
        action, gains = information_gain_action(context.selector_context, selector_table)
        assert action == context.reference.action
        assert set(gains) <= {"PROBE_SIGN", "PROBE_BLUE"}


def test_parse_visual_prediction_round_trip(bundle):
    context = bundle.contexts[0]
    prediction = context.oracle_prediction()
    parsed = parse_visual_prediction(prediction.as_payload())
    assert parsed.table.as_payload() == prediction.table.as_payload()
    assert parsed.movement_by_candidate == prediction.movement_by_candidate


@pytest.mark.parametrize(
    "mutator",
    [
        lambda payload: payload.update(schema_version="wrong"),
        lambda payload: payload["candidates"].pop(),
        lambda payload: payload["candidates"][0].update(candidate_id="C7"),
        lambda payload: payload["candidates"][0].update(red_role="unknown"),
        lambda payload: payload["candidates"][0].update(goal_color="blue"),
        lambda payload: payload["candidates"][0].update(extra="x"),
    ],
)
def test_parse_visual_prediction_rejects_invalid(bundle, mutator):
    payload = json.loads(json.dumps(bundle.contexts[0].oracle_prediction().as_payload()))
    mutator(payload)
    with pytest.raises(Exception):
        parse_visual_prediction(payload)


def test_selector_rejects_malformed_prediction(bundle):
    context = bundle.contexts[0]
    payload = context.oracle_prediction().as_payload()
    payload["candidates"][0]["sign_symbol"] = "Z"
    with pytest.raises(Exception):
        parse_visual_prediction(payload)


def test_selector_dependency_on_table(bundle):
    context = bundle.contexts[0]
    base = visual_selector(context.selector_context, context.oracle_prediction())
    assert base.action == "COMMIT"
    payload = context.oracle_prediction().as_payload()
    payload["candidates"][0].update(
        red_role="hazard",
        blue_role="goal",
        green_role="safe",
        goal_color="blue",
        sign_symbol="B",
    )
    changed = visual_selector(context.selector_context, parse_visual_prediction(payload))
    assert changed.valid
    assert changed.action != base.action
    paired_b = next(
        item
        for item in bundle.contexts
        if item.pair_id == context.pair_id and item.slot == "B"
    )
    cross = visual_selector(context.selector_context, paired_b.oracle_prediction())
    assert cross.valid
    assert cross.action != base.action


def test_synthetic_dry_run_uses_strict_parser_and_selector(bundle):
    from ruleshift.evaluator.vlm_visual_audit import synthetic_dry_run
    result = synthetic_dry_run(bundle)
    assert result["request_count"] == 36
    assert result["parsed"] == 36
    assert result["valid_selector"] == 36
    assert result["exact_tables"] == 36
    assert result["exact_actions"] == 36
    assert result["all_pass"]
    assert not result["failures"]
    assert result["model_loaded"] is False


def test_deterministic_build_digest():
    first = build_bundle()
    second = build_bundle()
    assert artifact_digest(first) == artifact_digest(second)
    assert canonical_json(first.requests[0].as_manifest_row()) == canonical_json(
        second.requests[0].as_manifest_row()
    )


def test_contact_sheets_are_human_only(bundle):
    assert len(bundle.contact_sheets) == 18
    for name, sheet in bundle.contact_sheets.items():
        assert name.endswith(".png")
        assert sheet.size[0] >= 1000
        assert sheet.size[1] >= 800


def test_control_images_are_not_model_prompts(bundle):
    for context in bundle.controls:
        assert context.context_id.startswith("v2-control-")
        assert "contact_sheet" not in context.prompt
        assert "HUMAN REVIEW ONLY" not in context.prompt
