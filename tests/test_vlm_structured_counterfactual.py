"""CPU-only tests for the structured counterfactual design audit."""

from __future__ import annotations

import pytest

from ruleshift.evaluator import vlm_decision
from ruleshift.evaluator.vlm_smoke import BASE_IDS
from ruleshift.evaluator.vlm_structured_counterfactual import (
    PredictionError,
    PredictionTable,
    SCHEMA_VERSION,
    audit_public_parser,
    exact_outcome_table,
    parse_prediction_payload,
    prompt_schema_example,
    public_description_table,
    random_outcome_table,
    score_selector_result,
    select_action,
    selector_values,
    summarize_rows,
    swap_roles,
    validate_table,
)


@pytest.fixture(scope="module")
def library():
    return vlm_decision.build_development_library()


@pytest.fixture(scope="module")
def selected(library):
    by_id = {context.context_id: (context, label) for context, label in zip(library.contexts, library.labels)}
    return [by_id[context_id] for context_id in BASE_IDS]


def test_public_description_table_is_schema_valid(selected):
    for context, _label in selected:
        for unknown in ("safe", "hazard"):
            table = public_description_table(context, unknown_role=unknown)
            validate_table(table, context)
            assert len(table.rules) == len(context.candidate_rules)
            assert [row.rule_id for row in table.rules] == list(context.candidate_rules)


def test_public_parser_reaches_all_twelve_reference_actions(selected):
    for unknown in ("safe", "hazard"):
        rows = []
        for context, label in selected:
            result = select_action(
                context, public_description_table(context, unknown_role=unknown)
            )
            rows.append(score_selector_result(context, label, result))
        summary = summarize_rows(rows)
        assert summary["optimal_action_accuracy"] == 1.0
        assert summary["action_counts"] == {
            "COMMIT": 4,
            "PROBE_SIGN": 4,
            "PROBE_BLUE": 4,
        }


def test_public_parser_regret_is_only_from_unspecified_blue_role(selected):
    rows = []
    for context, label in selected:
        result = select_action(context, public_description_table(context, unknown_role="safe"))
        rows.append(score_selector_result(context, label, result))
    summary = summarize_rows(rows)
    assert summary["mean_regret"] == pytest.approx(0.007291666666666548)
    assert summary["max_regret"] == pytest.approx(0.08749999999999858)
    assert summary["invalid_rate"] == 0.0


def test_exact_outcomes_reproduce_reference_values(selected):
    for context, label in selected:
        result = select_action(context, exact_outcome_table(context))
        assert result.valid
        assert result.action in label.optimal_actions
        assert result.values["COMMIT"] == pytest.approx(label.q_commit)
        if "PROBE_SIGN" in context.feasible_actions():
            assert result.values["PROBE_SIGN"] == pytest.approx(label.q_sign)
        if "PROBE_BLUE" in context.feasible_actions():
            assert result.values["PROBE_BLUE"] == pytest.approx(label.q_blue)


def test_changing_prediction_changes_selected_action(selected):
    context, _label = selected[-1]
    exact = select_action(context, exact_outcome_table(context))
    assert exact.action == "PROBE_BLUE"
    wrong_table = swap_roles(exact_outcome_table(context), "base", "red", "blue")
    wrong = select_action(context, wrong_table)
    assert wrong.action == "COMMIT"
    assert wrong.values["COMMIT"] > wrong.values["PROBE_BLUE"]


def test_missing_duplicate_and_contradictory_rows_are_rejected(selected):
    context, _label = selected[0]
    payload = public_description_table(context).as_payload()
    assert payload["schema_version"] == SCHEMA_VERSION

    missing = dict(payload)
    missing["predictions"] = payload["predictions"][:-1]
    with pytest.raises(PredictionError, match="missing candidate rules"):
        parse_prediction_payload(missing, context)

    duplicate = dict(payload)
    duplicate["predictions"] = payload["predictions"] + [payload["predictions"][0]]
    with pytest.raises(PredictionError, match="duplicate candidate rule"):
        parse_prediction_payload(duplicate, context)

    bad_goal = dict(payload)
    rows = [dict(row) for row in payload["predictions"]]
    rows[0]["red_role"] = "safe"
    bad_goal["predictions"] = rows
    with pytest.raises(PredictionError):
        parse_prediction_payload(bad_goal, context)


def test_parser_does_not_accept_unknown_fields(selected):
    context, _label = selected[0]
    payload = public_description_table(context).as_payload()
    payload["q_values"] = {"COMMIT": 1.0}
    with pytest.raises(PredictionError, match="unexpected top-level"):
        parse_prediction_payload(payload, context)


def test_random_tables_are_schema_valid(selected):
    for context, _label in selected:
        for seed in range(8):
            table = random_outcome_table(context, seed=seed)
            validate_table(table, context)
            assert len(table.rules) == len(context.candidate_rules)


def test_prompt_schema_example_has_no_reference_fields():
    example = prompt_schema_example()
    text = repr(example)
    assert "q_commit" not in text
    assert "best_action" not in text
    assert "reference" not in text
    assert example["schema_version"] == SCHEMA_VERSION


def test_audit_baselines_are_reported(selected):
    contexts = [context for context, _label in selected]
    labels = [label for _context, label in selected]
    audit = audit_public_parser(contexts, labels, unknown_role="safe", random_seeds=range(4))
    assert audit["public_description_parser"]["summary"]["optimal_action_accuracy"] == 1.0
    assert audit["exact_outcomes"]["summary"]["optimal_action_accuracy"] == 1.0
    assert audit["direct_action_baselines"]["always_commit"]["mean_regret"] == pytest.approx(
        2.0928107724292278
    )
    assert audit["direct_action_baselines"]["information_gain"]["optimal_action_accuracy"] > 0.9
    assert audit["random_outcomes"]["n_seeds"] == 4


def test_selector_rejects_incomplete_table_via_result(selected):
    context, _label = selected[0]
    table = public_description_table(context)
    incomplete = PredictionTable(table.rules[:-1])
    result = select_action(context, incomplete)
    assert not result.valid
    assert result.action == "COMMIT"
    assert "missing candidate rules" in (result.error or "")
