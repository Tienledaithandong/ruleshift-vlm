"""CPU-only RuleShift-VLM v2: visual rule induction and counterfactual planning.

The public interface is deliberately visual.  A pair of requests has byte-
identical non-image input: six opaque candidate slots, the same public map,
prior, posterior, costs, budget, and decision facts.  The two images bind the
same slots to different rule programs.  The exact selector recomputes the
reference action from the binding shown in each image; no reference action is
assigned by hand.

This module never loads a model and never performs inference.  It builds the
frozen proposed request manifest and the CPU audit used by the human gate.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from itertools import permutations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ruleshift.evaluator.vlm_decision import (
    ACTIONS,
    DecisionContext,
    Evidence,
    ToolCosts,
    build_development_contexts,
)
from ruleshift.evaluator.vlm_structured_counterfactual import (
    PredictionTable,
    RulePrediction,
    selector_values,
)
from ruleshift.evaluator.visual_rule_render import (
    CandidateVisual,
    RenderPalette,
    image_to_png_bytes,
    make_pair_contact_sheet,
    render_visual_evidence,
)
from ruleshift.public_api.grid_planner import plan_to_goal
from ruleshift.public_api.grid_rules import (
    BASE_RULE,
    RULE_BY_ID,
    GridRule,
    PublicGridMap,
    cell_role,
)
from ruleshift.public_api.grid_schemas import GRID_RULE_IDS

EXPERIMENT_ID = "vlm_visual_rule_induction_v2"
PUBLIC_SCHEMA_VERSION = "visual-rule-public-v1"
PREDICTION_SCHEMA_VERSION = "visual-rule-table-v1"
REQUEST_SCHEMA_VERSION = "visual-rule-request-v1"
BUILD_VERSION = "visual-rule-v2-cpu-1"
CANDIDATE_IDS = ("C1", "C2", "C3", "C4", "C5", "C6")
COLORS = ("red", "blue", "green")
ROLES = ("goal", "hazard", "safe")
MOVEMENTS = ("identity", "swap", "rotate", "slippery")
SIGN_SYMBOLS = ("A", "B", "C")
TIE_ORDER = ACTIONS
BASE_REQUESTS = 24
POSITIVE_CONTROLS = 6
NUISANCE_CONTROLS = 6
REQUEST_CAP = BASE_REQUESTS + POSITIVE_CONTROLS + NUISANCE_CONTROLS
AUTHORIZED_INFERENCE_REQUESTS = 0
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
QUANTIZATION = {
    "loader": "transformers",
    "quantization_backend": "bitsandbytes",
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
    "non_quantized_dtype": "float16",
    "attention_implementation": "sdpa",
    "device_map": {"": 0},
    "single_gpu": True,
    "local_files_only": True,
    "low_cpu_mem_usage": True,
    "offload": None,
    "quantization_aware_training": False,
    "fine_tuning": False,
}
ENVIRONMENT_LOCK = {
    "python": "3.13.x",
    "torch": "2.11.0+cu130",
    "cuda": "13.0",
    "transformers": "4.57.6",
    "bitsandbytes": "0.50.2",
    "accelerate": "1.10.1",
    "device": "NVIDIA Tesla T4 (free Kaggle tier)",
    "training": "none",
    "fine_tuning": "none",
}

# The ordered candidate slots are the public menu.  The slot-to-rule binding is
# the visual latent variable; it is never placed in the non-image payload.
ASSIGNMENT_A: tuple[str, ...] = tuple(GRID_RULE_IDS)
ASSIGNMENT_B: tuple[str, ...] = (
    "base",
    "hazard_goal_swap",
    "remap_rotate",
    "slippery",
    "remap_swap",
    "sign_composition",
)
# Positive control: a single two-slot semantic swap not used by either pair arm.
CONTROL_ASSIGNMENT: tuple[str, ...] = (
    "base",
    "remap_swap",
    "remap_rotate",
    "hazard_goal_swap",
    "slippery",
    "sign_composition",
)
MOVEMENT_BY_RULE: dict[str, str] = {
    "base": "identity",
    "remap_swap": "swap",
    "remap_rotate": "rotate",
    "slippery": "slippery",
    "hazard_goal_swap": "identity",
    "sign_composition": "identity",
}
SIGN_SYMBOL_BY_RULE: dict[str, str] = {
    "base": "A",
    "remap_swap": "A",
    "remap_rotate": "A",
    "slippery": "A",
    "hazard_goal_swap": "B",
    "sign_composition": "C",
}
SIGN_GLYPH_DESCRIPTION = {
    "A": "triangle",
    "B": "circle",
    "C": "square",
}
MOVEMENT_DESCRIPTION = {
    "identity": "one cell in the intended direction",
    "swap": "one cell opposite the intended direction",
    "rotate": "one cell 90 degrees clockwise from the intended direction",
    "slippery": "one of several possible landings around the intended direction",
}


class VisualPredictionError(ValueError):
    """A visual prediction is malformed, incomplete, or contradictory."""


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    source_context_id: str
    probe_action: str
    layout_id: str


PAIR_SPECS: tuple[PairSpec, ...] = (
    PairSpec("v2-pair-01", "vlm-dev-layout-a-all-uniform-cheap-0.00-blue:hazard", "PROBE_SIGN", "layout-a"),
    PairSpec("v2-pair-02", "vlm-dev-layout-a-all-uniform-cheap-0.00-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-a"),
    PairSpec("v2-pair-03", "vlm-dev-layout-b-all-uniform-cheap-0.00-blue:hazard", "PROBE_SIGN", "layout-b"),
    PairSpec("v2-pair-04", "vlm-dev-layout-b-all-uniform-default-0.00-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-b"),
    PairSpec("v2-pair-05", "vlm-dev-layout-c-all-uniform-cheap-0.00-blue:hazard", "PROBE_SIGN", "layout-c"),
    PairSpec("v2-pair-06", "vlm-dev-layout-c-all-uniform-default-0.00-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-c"),
    PairSpec("v2-pair-07", "vlm-dev-layout-a-base-remap-50-cheap-0.00-blue:hazard", "PROBE_SIGN", "layout-a"),
    PairSpec("v2-pair-08", "vlm-dev-layout-a-base-remap-50-cheap-0.05-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-a"),
    PairSpec("v2-pair-09", "vlm-dev-layout-b-base-remap-50-cheap-0.05-blue:goal", "PROBE_SIGN", "layout-b"),
    PairSpec("v2-pair-10", "vlm-dev-layout-b-base-remap-50-cheap-0.05-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-b"),
    PairSpec("v2-pair-11", "vlm-dev-layout-c-base-remap-50-cheap-0.05-blue:safe", "PROBE_SIGN", "layout-c"),
    PairSpec("v2-pair-12", "vlm-dev-layout-c-base-remap-50-cheap-0.05-sign:The red tile is not the hazard.", "PROBE_BLUE", "layout-c"),
)


@dataclass(frozen=True)
class CandidateSemantics:
    candidate_id: str
    rule_id: str
    goal_color: str
    roles: Mapping[str, str]
    movement: str
    sign_symbol: str

    @classmethod
    def from_rule(cls, candidate_id: str, rule_id: str) -> "CandidateSemantics":
        if candidate_id not in CANDIDATE_IDS:
            raise ValueError(f"invalid candidate id: {candidate_id!r}")
        if rule_id not in RULE_BY_ID:
            raise ValueError(f"unknown rule: {rule_id!r}")
        rule = RULE_BY_ID[rule_id]
        return cls(
            candidate_id=candidate_id,
            rule_id=rule_id,
            goal_color=rule.goal_color,
            roles={color: cell_role(rule, color) for color in COLORS},
            movement=MOVEMENT_BY_RULE[rule_id],
            sign_symbol=SIGN_SYMBOL_BY_RULE[rule_id],
        )

    def as_visual(self) -> CandidateVisual:
        return CandidateVisual(
            candidate_id=self.candidate_id,
            goal_color=self.goal_color,
            roles=dict(self.roles),
            movement=self.movement,
            sign_symbol=self.sign_symbol,
        )

    def as_prediction_row(self) -> RulePrediction:
        return RulePrediction(
            rule_id=self.candidate_id,
            goal_color=self.goal_color,
            roles=dict(self.roles),
            sign_clause=self.sign_symbol,
        )

    def as_hidden_payload(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "rule_id": self.rule_id,
            "goal_color": self.goal_color,
            "roles": dict(self.roles),
            "movement": self.movement,
            "sign_symbol": self.sign_symbol,
        }


def assignment_specs(assignment: Sequence[str]) -> tuple[CandidateSemantics, ...]:
    if len(assignment) != len(CANDIDATE_IDS):
        raise ValueError("assignment must bind six candidate slots")
    if len(set(assignment)) != len(CANDIDATE_IDS) or set(assignment) != set(GRID_RULE_IDS):
        raise ValueError("assignment must be a permutation of the six public rules")
    return tuple(
        CandidateSemantics.from_rule(candidate_id, rule_id)
        for candidate_id, rule_id in zip(CANDIDATE_IDS, assignment)
    )


def table_for_specs(specs: Sequence[CandidateSemantics]) -> PredictionTable:
    return PredictionTable(tuple(spec.as_prediction_row() for spec in specs))


def movement_rule(
    candidate_id: str,
    *,
    goal_color: str,
    roles: Mapping[str, str],
    movement: str,
) -> GridRule:
    """Build a planner-only rule from a visual prediction row."""

    if goal_color not in COLORS:
        raise ValueError(f"invalid goal colour: {goal_color!r}")
    if set(roles) != set(COLORS) or any(roles[color] not in ROLES for color in COLORS):
        raise ValueError("roles must cover three colours with goal/hazard/safe")
    if sum(roles[color] == "goal" for color in COLORS) != 1:
        raise ValueError("exactly one goal is required")
    if sum(roles[color] == "hazard" for color in COLORS) != 1:
        raise ValueError("exactly one hazard is required")
    if roles[goal_color] != "goal":
        raise ValueError("goal colour does not carry the goal role")
    hazard_color = next(color for color in COLORS if roles[color] == "hazard")
    safe_color = next(color for color in COLORS if roles[color] == "safe")
    movement = str(movement)
    if movement == "identity":
        move_map = dict(BASE_RULE.move_map)
        slip, slide = 0.10, 0.0
    elif movement == "swap":
        move_map = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
        slip, slide = 0.10, 0.0
    elif movement == "rotate":
        move_map = {"UP": "RIGHT", "RIGHT": "DOWN", "DOWN": "LEFT", "LEFT": "UP"}
        slip, slide = 0.10, 0.0
    elif movement == "slippery":
        move_map = dict(BASE_RULE.move_map)
        slip, slide = 0.80, 0.50
    else:
        raise ValueError(f"invalid movement: {movement!r}")
    symbol = "A"
    return GridRule(
        rule_id=f"pred-{candidate_id}",
        description="planner-only predicted rule",
        move_map=move_map,
        slip_prob=slip,
        slide_two_prob=slide,
        goal_color=goal_color,
        hazard_color=hazard_color,
        safe_color=safe_color,
        key_color=BASE_RULE.key_color,
        door_color=BASE_RULE.door_color,
        sign_clauses=(symbol, symbol, symbol),
    )


def commit_steps_for_prediction(
    prediction: "VisualPrediction",
    public_map: PublicGridMap,
    agent_position: tuple[int, int],
) -> dict[str, int]:
    steps: dict[str, int] = {}
    for row in prediction.table.rules:
        rule = movement_rule(
            row.rule_id,
            goal_color=row.goal_color,
            roles=row.roles,
            movement=prediction.movement_by_candidate[row.rule_id],
        )
        plan = plan_to_goal(rule, public_map, agent_position)
        if not plan and public_map.markers.get(row.goal_color) != tuple(agent_position):
            raise VisualPredictionError(f"predicted rule {row.rule_id} has no plan to goal")
        steps[row.rule_id] = len(plan)
    return steps


@dataclass(frozen=True)
class VisualPrediction:
    table: PredictionTable
    movement_by_candidate: Mapping[str, str]

    def as_payload(self) -> dict[str, Any]:
        rows = []
        by_id = self.table.by_rule()
        for candidate_id in CANDIDATE_IDS:
            row = by_id[candidate_id]
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "goal_color": row.goal_color,
                    "red_role": row.roles["red"],
                    "blue_role": row.roles["blue"],
                    "green_role": row.roles["green"],
                    "movement": self.movement_by_candidate[candidate_id],
                    "sign_symbol": row.sign_clause,
                }
            )
        return {"schema_version": PREDICTION_SCHEMA_VERSION, "candidates": rows}


def _role_count(roles: Mapping[str, str], role: str) -> int:
    return sum(value == role for value in roles.values())


def _validate_prediction_rows(
    table: PredictionTable,
    movement_by_candidate: Mapping[str, str],
    *,
    candidate_ids: Sequence[str] = CANDIDATE_IDS,
) -> None:
    by_id = table.by_rule()
    if set(by_id) != set(candidate_ids) or len(table.rules) != len(candidate_ids):
        raise VisualPredictionError("prediction must contain every candidate exactly once")
    if set(movement_by_candidate) != set(candidate_ids):
        raise VisualPredictionError("movement map must cover every candidate exactly once")
    for row in table.rules:
        if row.goal_color not in COLORS:
            raise VisualPredictionError(f"invalid goal colour for {row.rule_id}")
        if set(row.roles) != set(COLORS):
            raise VisualPredictionError(f"roles do not cover three colours for {row.rule_id}")
        if any(row.roles[color] not in ROLES for color in COLORS):
            raise VisualPredictionError(f"invalid role for {row.rule_id}")
        for role in ROLES:
            if _role_count(row.roles, role) != 1:
                raise VisualPredictionError(f"each role must occur once for {row.rule_id}")
        if row.roles[row.goal_color] != "goal":
            raise VisualPredictionError(f"goal colour mismatch for {row.rule_id}")
        if row.sign_clause not in SIGN_SYMBOLS:
            raise VisualPredictionError(f"invalid sign symbol for {row.rule_id}")
        if movement_by_candidate[row.rule_id] not in MOVEMENTS:
            raise VisualPredictionError(f"invalid movement for {row.rule_id}")


def parse_visual_prediction(payload: Any) -> VisualPrediction:
    if not isinstance(payload, Mapping):
        raise VisualPredictionError("prediction must be a JSON object")
    if set(payload) != {"schema_version", "candidates"}:
        raise VisualPredictionError("prediction top-level keys must be schema_version and candidates")
    if payload.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise VisualPredictionError("wrong synthetic schema_version")
    raw_rows = payload.get("candidates")
    if not isinstance(raw_rows, list):
        raise VisualPredictionError("candidates must be a list")
    expected_fields = {
        "candidate_id",
        "goal_color",
        "red_role",
        "blue_role",
        "green_role",
        "movement",
        "sign_symbol",
    }
    rows: list[RulePrediction] = []
    movement: dict[str, str] = {}
    seen: set[str] = set()
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise VisualPredictionError("each candidate must be an object")
        if set(raw) != expected_fields:
            raise VisualPredictionError("candidate fields are not exact")
        candidate_id = raw["candidate_id"]
        if not isinstance(candidate_id, str) or candidate_id in seen:
            raise VisualPredictionError("candidate ids must be unique strings")
        seen.add(candidate_id)
        goal = raw["goal_color"]
        roles = {
            "red": raw["red_role"],
            "blue": raw["blue_role"],
            "green": raw["green_role"],
        }
        if any(not isinstance(value, str) for value in roles.values()):
            raise VisualPredictionError("role fields must be strings")
        movement_value = raw["movement"]
        symbol = raw["sign_symbol"]
        if not isinstance(movement_value, str) or not isinstance(symbol, str):
            raise VisualPredictionError("movement and sign_symbol must be strings")
        rows.append(
            RulePrediction(
                rule_id=candidate_id,
                goal_color=str(goal),
                roles=roles,
                sign_clause=symbol,
            )
        )
        movement[candidate_id] = movement_value
    table = PredictionTable(tuple(rows))
    _validate_prediction_rows(table, movement)
    return VisualPrediction(table=table, movement_by_candidate=movement)


def random_visual_prediction(seed: int) -> VisualPrediction:
    import random

    rng = random.Random(int(seed))
    rows: list[RulePrediction] = []
    movement: dict[str, str] = {}
    for candidate_id in CANDIDATE_IDS:
        goal = rng.choice(COLORS)
        others = [color for color in COLORS if color != goal]
        hazard = rng.choice(others)
        roles = {color: "safe" for color in COLORS}
        roles[goal] = "goal"
        roles[hazard] = "hazard"
        rows.append(
            RulePrediction(
                rule_id=candidate_id,
                goal_color=goal,
                roles=roles,
                sign_clause=rng.choice(SIGN_SYMBOLS),
            )
        )
        movement[candidate_id] = rng.choice(MOVEMENTS)
    return VisualPrediction(PredictionTable(tuple(rows)), movement)


@dataclass(frozen=True)
class VisualSelectorResult:
    action: str
    values: Mapping[str, float]
    valid: bool
    error: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "selected_action": self.action,
            "values": dict(self.values),
            "valid": self.valid,
            "error": self.error,
        }


def _selector_objects_for(context, prediction):
    table = prediction.table
    _validate_prediction_rows(
        table,
        prediction.movement_by_candidate,
        candidate_ids=CANDIDATE_IDS,
    )
    actual_ids = tuple(context.candidate_rules)
    if len(actual_ids) != len(CANDIDATE_IDS):
        raise VisualPredictionError("selector context does not have six candidate rules")
    by_id = table.by_rule()
    rows = []
    steps = {}
    for candidate_id, actual_id in zip(CANDIDATE_IDS, actual_ids):
        row = by_id[candidate_id]
        movement = prediction.movement_by_candidate[candidate_id]
        rows.append(
            RulePrediction(
                rule_id=actual_id,
                goal_color=row.goal_color,
                roles=dict(row.roles),
                sign_clause=row.sign_clause,
            )
        )
        rule = movement_rule(
            actual_id,
            goal_color=row.goal_color,
            roles=row.roles,
            movement=movement,
        )
        plan = plan_to_goal(rule, context.public_map, tuple(context.agent_position))
        if not plan and context.public_map.markers.get(row.goal_color) != tuple(context.agent_position):
            raise VisualPredictionError("predicted rule has no plan to goal")
        steps[actual_id] = len(plan)
    selector_context = replace(context, commit_steps_by_rule=steps)
    selector_table = PredictionTable(tuple(rows))
    return selector_context, selector_table


def visual_selector(
    context: DecisionContext,
    prediction: VisualPrediction,
) -> VisualSelectorResult:
    try:
        selector_context, selector_table = _selector_objects_for(context, prediction)
        values = selector_values(selector_context, selector_table, validate=False)
    except (VisualPredictionError, ValueError) as exc:
        return VisualSelectorResult("COMMIT", {}, False, str(exc))
    feasible = context.feasible_actions()
    candidates = [candidate for candidate in feasible if candidate in values]
    if not candidates:
        return VisualSelectorResult("COMMIT", values, False, "no feasible selector action")
    action = max(
        candidates,
        key=lambda candidate: (values[candidate], -TIE_ORDER.index(candidate)),
    )
    return VisualSelectorResult(action, values, True, None)


def _normalise(weights):
    total = float(sum(weights))
    if total <= 0.0:
        raise VisualPredictionError("cannot normalise zero mass")
    return tuple(float(value) / total for value in weights)


def _condition(posterior, likelihoods):
    weighted = [max(0.0, float(p)) * max(0.0, float(l)) for p, l in zip(posterior, likelihoods)]
    if sum(weighted) <= 0.0:
        return None
    return _normalise(weighted)


def _payoff(context, role):
    if role == "goal":
        return float(context.success_reward)
    if role == "hazard":
        return float(context.hazard_penalty)
    return 0.0


def reference_values(context, table):
    by_rule = table.by_rule()
    rules = tuple(context.candidate_rules)
    if set(by_rule) != set(rules):
        raise VisualPredictionError("reference table does not cover the candidate menu")
    posterior0 = tuple(float(value) for value in context.posterior)
    sign_cost = int(context.costs.sign)
    blue_cost = int(context.costs.blue)
    error = float(context.inspect_error)

    def commit_value(posterior):
        target_index = max(range(len(rules)), key=lambda index: (posterior[index], -index))
        target_rule = rules[target_index]
        target_color = by_rule[target_rule].goal_color
        expected = 0.0
        for index, rule in enumerate(rules):
            expected += posterior[index] * _payoff(context, by_rule[rule].roles[target_color])
        return expected - float(context.step_cost) * int(context.commit_steps_by_rule[target_rule])

    def sign_observations(posterior):
        masses = {}
        for mass, rule in zip(posterior, rules):
            if mass <= 0.0:
                continue
            symbol = by_rule[rule].sign_clause
            if symbol is None:
                raise VisualPredictionError("missing sign symbol")
            masses[symbol] = masses.get(symbol, 0.0) + mass
        return list(masses.items())

    def blue_observations(posterior):
        masses = {}
        for mass, rule in zip(posterior, rules):
            if mass <= 0.0:
                continue
            truth = by_rule[rule].roles["blue"]
            for observed in ROLES:
                likelihood = 1.0 - error if observed == truth else error / 2.0
                if likelihood > 0.0:
                    masses[observed] = masses.get(observed, 0.0) + mass * likelihood
        return list(masses.items())

    def condition_sign(posterior, symbol):
        conditioned = _condition(posterior, [1.0 if by_rule[rule].sign_clause == symbol else 0.0 for rule in rules])
        if conditioned is None:
            raise VisualPredictionError("zero posterior mass for sign symbol")
        return conditioned

    def condition_blue(posterior, observed):
        conditioned = _condition(
            posterior,
            [1.0 - error if by_rule[rule].roles["blue"] == observed else error / 2.0 for rule in rules],
        )
        if conditioned is None:
            raise VisualPredictionError("zero posterior mass for blue observation")
        return conditioned

    def value(posterior, budget, sign_used, blue_used, probes_left):
        best = commit_value(posterior)
        if probes_left <= 0:
            return best
        if not sign_used and context.sign_side is not None and budget >= sign_cost:
            total = -float(sign_cost)
            for symbol, mass in sign_observations(posterior):
                total += mass * value(condition_sign(posterior, symbol), budget - sign_cost, True, blue_used, probes_left - 1)
            best = max(best, total)
        if not blue_used and budget >= blue_cost:
            total = -float(blue_cost)
            for observed, mass in blue_observations(posterior):
                total += mass * value(condition_blue(posterior, observed), budget - blue_cost, sign_used, True, probes_left - 1)
            best = max(best, total)
        return best

    values = {"COMMIT": commit_value(posterior0)}
    if "PROBE_SIGN" in context.feasible_actions():
        total = -float(sign_cost)
        for symbol, mass in sign_observations(posterior0):
            total += mass * value(condition_sign(posterior0, symbol), int(context.remaining_budget) - sign_cost, True, bool(context.used_blue), int(context.max_probes) - 1)
        values["PROBE_SIGN"] = total
    if "PROBE_BLUE" in context.feasible_actions():
        total = -float(blue_cost)
        for observed, mass in blue_observations(posterior0):
            total += mass * value(condition_blue(posterior0, observed), int(context.remaining_budget) - blue_cost, bool(context.used_sign), True, int(context.max_probes) - 1)
        values["PROBE_BLUE"] = total
    return values


@dataclass(frozen=True)
class ExactReference:
    action: str
    optimal_actions: tuple[str, ...]
    values: Mapping[str, float]
    best_value: float
    runner_up_value: float
    margin: float
    selector_values: Mapping[str, float]
    recurrence_values: Mapping[str, float]
    commit_steps: Mapping[str, int]
    slot_to_rule: Mapping[str, str]
    latent_rule: str

    def as_payload(self):
        return {
            "action": self.action,
            "optimal_actions": list(self.optimal_actions),
            "values": dict(self.values),
            "best_value": self.best_value,
            "runner_up_value": self.runner_up_value,
            "margin": self.margin,
            "selector_values": dict(self.selector_values),
            "recurrence_values": dict(self.recurrence_values),
            "commit_steps": dict(self.commit_steps),
            "slot_to_rule": dict(self.slot_to_rule),
            "latent_rule": self.latent_rule,
        }


def selector_context_for(base, specs, *, context_id):
    actual = tuple(base.candidate_rules)
    if len(actual) != len(specs):
        raise VisualPredictionError("candidate menu and visual binding differ in length")
    steps = {}
    for actual_id, spec in zip(actual, specs):
        plan = plan_to_goal(RULE_BY_ID[spec.rule_id], base.public_map, tuple(base.agent_position))
        goal = RULE_BY_ID[spec.rule_id].goal_color
        if not plan and base.public_map.markers.get(goal) != tuple(base.agent_position):
            raise VisualPredictionError("no commit plan for " + spec.rule_id)
        steps[actual_id] = len(plan)
    return DecisionContext(
        context_id=context_id,
        layout_id=base.layout_id,
        public_map=base.public_map,
        agent_position=tuple(base.agent_position),
        candidate_rules=actual,
        prior=tuple(base.prior),
        posterior=tuple(base.posterior),
        evidence=tuple(base.evidence),
        sign_side=base.sign_side,
        inspect_error=base.inspect_error,
        costs=base.costs,
        tool_budget=base.tool_budget,
        max_probes=base.max_probes,
        commit_steps_by_rule=steps,
        step_cost=base.step_cost,
        success_reward=base.success_reward,
        hazard_penalty=base.hazard_penalty,
        stratum=base.stratum,
    )


def _selector_table_for_specs(context, specs):
    rows = []
    for actual_id, spec in zip(context.candidate_rules, specs):
        rows.append(
            RulePrediction(
                rule_id=actual_id,
                goal_color=spec.goal_color,
                roles=dict(spec.roles),
                sign_clause=spec.sign_symbol,
            )
        )
    return PredictionTable(tuple(rows))


def exact_reference_for(base, specs, *, context_id):
    table = table_for_specs(specs)
    context = selector_context_for(base, specs, context_id=context_id)
    selector_table = _selector_table_for_specs(context, specs)
    recurrence = reference_values(context, selector_table)
    selector = selector_values(context, selector_table, validate=False)
    if set(recurrence) != set(selector):
        raise AssertionError("reference recurrences expose different feasible actions")
    for action in recurrence:
        if abs(float(recurrence[action]) - float(selector[action])) > 1e-8:
            raise AssertionError("reference recurrence mismatch for " + context_id + " " + action)
    feasible = context.feasible_actions()
    best = max(float(recurrence[action]) for action in feasible)
    optimal = tuple(action for action in feasible if abs(float(recurrence[action]) - best) <= 1e-9)
    action = min(optimal, key=TIE_ORDER.index)
    runner_up = max((float(recurrence[candidate]) for candidate in feasible if candidate != action), default=float(recurrence[action]))
    latent = max(range(len(context.candidate_rules)), key=lambda index: (context.posterior[index], -index))
    return (
        context,
        table,
        ExactReference(
            action=action,
            optimal_actions=optimal,
            values={key: float(value) for key, value in recurrence.items()},
            best_value=float(best),
            runner_up_value=float(runner_up),
            margin=float(best - runner_up),
            selector_values={key: float(value) for key, value in selector.items()},
            recurrence_values={key: float(value) for key, value in recurrence.items()},
            commit_steps=dict(context.commit_steps_by_rule),
            slot_to_rule={spec.candidate_id: spec.rule_id for spec in specs},
            latent_rule=context.candidate_rules[latent],
        ),
    )


def public_payload_for(base):
    return {
        "schema_version": PUBLIC_SCHEMA_VERSION,
        "layout_id": base.layout_id,
        "public_map": base.public_map.to_payload(),
        "agent_position": list(base.agent_position),
        "candidate_slots": list(CANDIDATE_IDS),
        "prior": [float(value) for value in base.prior],
        "posterior": [float(value) for value in base.posterior],
        "evidence": [item.as_payload() for item in base.evidence],
        "sign_side": base.sign_side,
        "inspect_error": float(base.inspect_error),
        "tool_costs": base.costs.as_payload(),
        "tool_budget": int(base.tool_budget),
        "spent_units": int(base.spent_units),
        "remaining_budget": int(base.remaining_budget),
        "max_probes": int(base.max_probes),
        "horizon": int(base.max_probes) + 1,
        "feasible_actions": list(base.feasible_actions()),
        "step_cost": float(base.step_cost),
        "success_reward": float(base.success_reward),
        "hazard_penalty": float(base.hazard_penalty),
        "visual_evidence": {
            "query_panel": "upper grid",
            "candidate_panels": "six labelled rows",
            "channels": ["red/blue/green interactions", "movement outcome", "sign glyph"],
        },
    }


def canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def payload_sha256(payload):
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


PROMPT_TEMPLATE = """You are given one visual evidence image for a six-slot grid rule-induction task.

The upper panel is the query grid. The agent is the dark circle with a light ring.
The three coloured marker tiles are red, blue, and green; the query grid does not
label their roles. The lower panel has six labelled candidate rows C1 through C6.
Each row is one candidate slot. In each row, three pairs of before/after frames
show the agent interacting with the red, blue, and green marker in that order.
The movement mini-grid shows the outcome of an intended upward move. The sign
board shows one visual glyph.

Read the image and infer, for every candidate slot:
- which colour is the goal, which is the hazard, and which is safe;
- the movement class;
- the sign glyph.

Movement codes:
__MOVEMENTS__

Sign glyph codes:
__SIGNS__

The candidate labels are opaque slots, not known rules. Different images may bind
the same slot labels to different meanings. Do not use filenames, request ids, or
outside knowledge. Return only one JSON object, with no markdown and no commentary,
using exactly this schema:

{
  "schema_version": "__SCHEMA__",
  "candidates": [
    {
      "candidate_id": "C1",
      "goal_color": "red|blue|green",
      "red_role": "goal|hazard|safe",
      "blue_role": "goal|hazard|safe",
      "green_role": "goal|hazard|safe",
      "movement": "identity|swap|rotate|slippery",
      "sign_symbol": "A|B|C"
    }
  ]
}

Include every candidate C1 through C6 exactly once. Each candidate has exactly one
goal, one hazard, and one safe role. The goal_color must carry the goal role.
The public decision facts are:

__PUBLIC__
"""


def public_prompt(public_payload):
    movement_lines = "\n".join(
        "- " + key + ": " + MOVEMENT_DESCRIPTION[key] for key in MOVEMENTS
    )
    sign_lines = "\n".join(
        "- " + key + ": " + SIGN_GLYPH_DESCRIPTION[key] for key in SIGN_SYMBOLS
    )
    return (
        PROMPT_TEMPLATE.replace("__MOVEMENTS__", movement_lines)
        .replace("__SIGNS__", sign_lines)
        .replace("__SCHEMA__", PREDICTION_SCHEMA_VERSION)
        .replace("__PUBLIC__", canonical_json(public_payload))
    )


@dataclass(frozen=True)
class VisualDecisionContext:
    context_id: str
    pair_id: str
    slot: str
    kind: str
    source_context_id: str
    candidate_specs: tuple[CandidateSemantics, ...]
    public_payload: Mapping[str, Any]
    selector_context: DecisionContext
    exact_table: PredictionTable
    reference: ExactReference
    image_style: str = "default"

    @property
    def candidate_ids(self):
        return CANDIDATE_IDS

    @property
    def visual_candidates(self):
        return tuple(spec.as_visual() for spec in self.candidate_specs)

    @property
    def public_sha256(self):
        return payload_sha256(self.public_payload)

    @property
    def prompt(self):
        return public_prompt(self.public_payload)

    @property
    def prompt_sha256(self):
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def oracle_prediction(self):
        return VisualPrediction(
            table=self.exact_table,
            movement_by_candidate={
                spec.candidate_id: spec.movement for spec in self.candidate_specs
            },
        )

    def render(self):
        return render_visual_evidence(
            self.selector_context.public_map,
            self.selector_context.agent_position,
            self.visual_candidates,
            style=self.image_style,
        )

    def as_public_manifest_row(self):
        return {
            "context_id": self.context_id,
            "kind": "query",
            "public_payload": dict(self.public_payload),
            "public_payload_sha256": self.public_sha256,
            "prompt_sha256": self.prompt_sha256,
        }

    def as_reference_manifest_row(self):
        return {
            "context_id": self.context_id,
            "pair_id": self.pair_id,
            "slot": self.slot,
            "kind": self.kind,
            "source_context_id": self.source_context_id,
            "candidates": [spec.as_hidden_payload() for spec in self.candidate_specs],
            "exact_table": self.exact_table.as_payload(),
            "reference": self.reference.as_payload(),
            "image_style": self.image_style,
        }


def build_base_contexts():
    base_by_id = {context.context_id: context for context in build_development_contexts()}
    contexts = []
    for pair in PAIR_SPECS:
        base = base_by_id.get(pair.source_context_id)
        if base is None:
            raise KeyError("missing source context: " + pair.source_context_id)
        if base.layout_id != pair.layout_id:
            raise AssertionError("layout mismatch for " + pair.pair_id)
        if base.sign_side != 0:
            raise AssertionError("v2 expects side-0 sign vocabulary: " + pair.pair_id)
        public_payload = public_payload_for(base)
        for slot, assignment in (("A", ASSIGNMENT_A), ("B", ASSIGNMENT_B)):
            specs = assignment_specs(assignment)
            context_id = pair.pair_id + "-" + slot.lower()
            selector_context, table, reference = exact_reference_for(
                base, specs, context_id=context_id
            )
            contexts.append(
                VisualDecisionContext(
                    context_id=context_id,
                    pair_id=pair.pair_id,
                    slot=slot,
                    kind="base",
                    source_context_id=base.context_id,
                    candidate_specs=specs,
                    public_payload=public_payload,
                    selector_context=selector_context,
                    exact_table=table,
                    reference=reference,
                )
            )
    by_pair = {}
    for context in contexts:
        by_pair.setdefault(context.pair_id, []).append(context)
    for pair_id, members in by_pair.items():
        if len(members) != 2:
            raise AssertionError(pair_id + " does not have exactly two members")
        if members[0].public_sha256 != members[1].public_sha256:
            raise AssertionError(pair_id + " public payloads differ")
        if members[0].reference.action != "COMMIT" or members[0].reference.optimal_actions != ("COMMIT",):
            raise AssertionError(pair_id + " A is not a pure COMMIT reference")
        expected_probe = next(spec.probe_action for spec in PAIR_SPECS if spec.pair_id == pair_id)
        if members[1].reference.action != expected_probe or members[1].reference.optimal_actions != (expected_probe,):
            raise AssertionError(pair_id + " B is not a pure " + expected_probe + " reference")
        if set(members[0].reference.optimal_actions) & set(members[1].reference.optimal_actions):
            raise AssertionError(pair_id + " optimal-action sets overlap")
    if len(contexts) != BASE_REQUESTS:
        raise AssertionError("expected 24 base visual contexts")
    return tuple(contexts)


def build_controls(base_contexts):
    by_pair = {context.pair_id: context for context in base_contexts if context.slot == "A"}
    positive_sources = [by_pair["v2-pair-" + str(index).zfill(2)] for index in range(1, 7)]
    nuisance_sources = [by_pair["v2-pair-" + str(index).zfill(2)] for index in range(7, 13)]
    controls = []
    for index, source in enumerate(positive_sources, start=1):
        specs = assignment_specs(CONTROL_ASSIGNMENT)
        context_id = "v2-control-pos-" + str(index).zfill(2)
        selector_context, table, reference = exact_reference_for(
            source.selector_context, specs, context_id=context_id
        )
        if reference.action == source.reference.action:
            raise AssertionError("positive control " + str(index) + " did not change the exact action")
        if reference.action not in ("PROBE_SIGN", "PROBE_BLUE"):
            raise AssertionError("positive control " + str(index) + " is not a probe action")
        controls.append(
            VisualDecisionContext(
                context_id=context_id,
                pair_id="",
                slot="POS",
                kind="positive_control",
                source_context_id=source.context_id,
                candidate_specs=specs,
                public_payload=source.public_payload,
                selector_context=selector_context,
                exact_table=table,
                reference=reference,
                image_style="default",
            )
        )
    for index, source in enumerate(nuisance_sources, start=1):
        specs = assignment_specs(ASSIGNMENT_A)
        context_id = "v2-control-nui-" + str(index).zfill(2)
        selector_context, table, reference = exact_reference_for(
            source.selector_context, specs, context_id=context_id
        )
        if reference.action != source.reference.action:
            raise AssertionError("nuisance control " + str(index) + " changed the exact action")
        controls.append(
            VisualDecisionContext(
                context_id=context_id,
                pair_id="",
                slot="NUI",
                kind="nuisance_control",
                source_context_id=source.context_id,
                candidate_specs=specs,
                public_payload=source.public_payload,
                selector_context=selector_context,
                exact_table=table,
                reference=reference,
                image_style="dusk",
            )
        )
    if len(controls) != POSITIVE_CONTROLS + NUISANCE_CONTROLS:
        raise AssertionError("expected twelve controls")
    return tuple(controls)


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    kind: str
    context_id: str
    source_context_id: str
    image_path: str
    image_sha256: str
    public_sha256: str
    prompt_sha256: str
    cache_key: str
    prompt: str
    public_payload: Mapping[str, Any]
    image_bytes: bytes
    image: Any

    def as_manifest_row(self):
        return {
            "request_id": self.request_id,
            "kind": self.kind,
            "context_id": self.context_id,
            "image_path": self.image_path,
            "image_sha256": self.image_sha256,
            "public_payload_sha256": self.public_sha256,
            "prompt_sha256": self.prompt_sha256,
            "cache_key": self.cache_key,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "quantization_policy": dict(QUANTIZATION),
            "authorized": False,
            "status": "PLANNED_NOT_AUTHORIZED",
        }


def _cache_key(image_sha256, prompt_sha256):
    identity = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization_policy": QUANTIZATION,
        "prompt_sha256": prompt_sha256,
        "image_sha256": image_sha256,
        "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "renderer_layout": "visual-catalog-v1",
    }
    return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


def build_requests(base_contexts, controls):
    ordered = list(base_contexts) + list(controls)
    requests = []
    for index, context in enumerate(ordered):
        image = context.render()
        image_bytes = image_to_png_bytes(image)
        image_sha = hashlib.sha256(image_bytes).hexdigest()
        prompt = public_prompt(context.public_payload)
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if context.kind == "base":
            request_id = "vlm-v2-q-" + str(index + 1).zfill(3)
            image_path = "images/query-" + str(index + 1).zfill(3) + ".png"
            request_kind = "query"
        elif context.kind == "positive_control":
            control_index = index - len(base_contexts) + 1
            request_id = "vlm-v2-cp-" + str(control_index).zfill(2)
            image_path = "images/control-positive-" + str(control_index).zfill(2) + ".png"
            request_kind = "positive_control"
        elif context.kind == "nuisance_control":
            control_index = index - len(base_contexts) - POSITIVE_CONTROLS + 1
            request_id = "vlm-v2-cn-" + str(control_index).zfill(2)
            image_path = "images/control-nuisance-" + str(control_index).zfill(2) + ".png"
            request_kind = "nuisance_control"
        else:
            raise ValueError("unknown context kind: " + context.kind)
        requests.append(
            RequestRecord(
                request_id=request_id,
                kind=request_kind,
                context_id=context.context_id,
                source_context_id=context.source_context_id,
                image_path=image_path,
                image_sha256=image_sha,
                public_sha256=context.public_sha256,
                prompt_sha256=prompt_sha,
                cache_key=_cache_key(image_sha, prompt_sha),
                prompt=prompt,
                public_payload=context.public_payload,
                image_bytes=image_bytes,
                image=image,
            )
        )
    if len(requests) != REQUEST_CAP:
        raise AssertionError("expected exactly 36 proposed requests")
    if len({request.cache_key for request in requests}) != REQUEST_CAP:
        raise AssertionError("cache keys are not unique")
    by_context = {request.context_id: request for request in requests}
    for pair in PAIR_SPECS:
        left = by_context[pair.pair_id + "-a"]
        right = by_context[pair.pair_id + "-b"]
        if left.image_sha256 == right.image_sha256:
            raise AssertionError("paired images are identical: " + pair.pair_id)
    return tuple(requests)


def build_contact_sheets(base_contexts, controls):
    by_pair = {}
    for context in base_contexts:
        by_pair.setdefault(context.pair_id, []).append(context)
    sheets = {}
    for pair in PAIR_SPECS:
        members = sorted(by_pair[pair.pair_id], key=lambda context: context.slot)
        left, right = members
        title = "PAIR " + pair.pair_id + " / " + pair.layout_id
        left_caption = "slot A / exact " + left.reference.action + " / " + left.source_context_id
        right_caption = "slot B / exact " + right.reference.action + " / " + right.source_context_id
        sheets["pair-" + pair.pair_id.split("-")[-1] + ".png"] = make_pair_contact_sheet(
            left.render(),
            right.render(),
            title=title,
            left_caption=left_caption,
            right_caption=right_caption,
        )
    positives = [context for context in controls if context.kind == "positive_control"]
    nuisances = [context for context in controls if context.kind == "nuisance_control"]
    for index, (positive, nuisance) in enumerate(zip(positives, nuisances), start=1):
        sheets["control-" + str(index).zfill(2) + ".png"] = make_pair_contact_sheet(
            positive.render(),
            nuisance.render(),
            title="CONTROL SET " + str(index).zfill(2),
            left_caption="positive / exact " + positive.reference.action,
            right_caption="nuisance / exact " + nuisance.reference.action,
        )
    return sheets


@dataclass(frozen=True)
class VisualBundle:
    contexts: tuple[VisualDecisionContext, ...]
    controls: tuple[VisualDecisionContext, ...]
    requests: tuple[RequestRecord, ...]
    images: Mapping[str, Any]
    contact_sheets: Mapping[str, Any]

    @property
    def all_contexts(self):
        return self.contexts + self.controls


def build_bundle():
    contexts = build_base_contexts()
    controls = build_controls(contexts)
    requests = build_requests(contexts, controls)
    images = {request.context_id: request.image for request in requests}
    contact_sheets = build_contact_sheets(contexts, controls)
    return VisualBundle(
        contexts=contexts,
        controls=controls,
        requests=requests,
        images=images,
        contact_sheets=contact_sheets,
    )


def artifact_digest(bundle):
    payload = {
        "public_manifest": [context.as_public_manifest_row() for context in bundle.contexts],
        "reference_manifest": [
            context.as_reference_manifest_row() for context in bundle.all_contexts
        ],
        "request_manifest": [request.as_manifest_row() for request in bundle.requests],
        "images": {
            context_id: hashlib.sha256(image_to_png_bytes(image)).hexdigest()
            for context_id, image in sorted(bundle.images.items())
        },
        "contact_sheets": {
            name: hashlib.sha256(image_to_png_bytes(image)).hexdigest()
            for name, image in sorted(bundle.contact_sheets.items())
        },
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
