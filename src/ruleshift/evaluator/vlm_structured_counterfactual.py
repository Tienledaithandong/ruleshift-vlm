"""CPU design audit for structured counterfactual prediction.

This module is evaluator-side.  It defines the proposed structured outcome
contract, a strict parser, and a finite-horizon selector that consumes only a
predicted outcome table plus public decision facts.  It also contains a
public-description parser used solely to test whether the VLM is necessary on
the existing development benchmark.

The privileged exact outcome table is isolated in `exact_outcome_table`; it is
an upper-bound sanity check, never a prompt or selector input.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ruleshift.public_api.grid_rules import RULE_BY_ID, cell_role, sign_clause

EXPERIMENT_ID = "vlm_structured_counterfactual_v1"
SCHEMA_VERSION = "structured-counterfactual-table-v1"
REQUEST_CAP = 36
PER_ARM_REQUEST_CAP = 18
BENCHMARK_PER_ARM = 12
CONTROL_PER_ARM = 6
COLORS = ("red", "blue", "green")
ROLES = ("goal", "hazard", "safe")
TIE_ORDER = ("COMMIT", "PROBE_SIGN", "PROBE_BLUE")
SIDE0_CLAUSES = (
    "The red tile is not the hazard.",
    "The red tile is not the goal.",
)
DECISION = "REDESIGN_BENCHMARK_REQUIRED"

_GOAL_RE = re.compile(r"(red|blue|green)(?: tile)? is the goal")
_HAZARD_RE = re.compile(r"(red|blue|green)(?: tile)? is a hazard")


class PredictionError(ValueError):
    """A structured prediction is missing, malformed, or contradictory."""


@dataclass(frozen=True)
class RulePrediction:
    rule_id: str
    goal_color: str
    roles: Mapping[str, str]
    sign_clause: str | None

    def as_payload(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "goal_color": self.goal_color,
            "red_role": self.roles["red"],
            "blue_role": self.roles["blue"],
            "green_role": self.roles["green"],
            "sign_clause": self.sign_clause,
        }


@dataclass(frozen=True)
class PredictionTable:
    rules: tuple[RulePrediction, ...]

    def by_rule(self) -> dict[str, RulePrediction]:
        return {row.rule_id: row for row in self.rules}

    def as_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "predictions": [row.as_payload() for row in self.rules],
        }


@dataclass(frozen=True)
class SelectorResult:
    action: str
    values: Mapping[str, float]
    valid: bool = True
    error: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "selected_action": self.action,
            "values": dict(self.values),
            "valid": self.valid,
            "error": self.error,
        }


def _role_count(roles: Mapping[str, str], role: str) -> int:
    return sum(value == role for value in roles.values())


def validate_table(
    table: PredictionTable,
    context: Any,
    *,
    allow_extra: bool = False,
) -> None:
    candidate_ids = tuple(context.candidate_rules)
    seen: set[str] = set()
    for row in table.rules:
        if row.rule_id not in candidate_ids:
            if allow_extra:
                continue
            raise PredictionError(f"unknown candidate rule: {row.rule_id}")
        if row.rule_id in seen:
            raise PredictionError(f"duplicate candidate rule: {row.rule_id}")
        seen.add(row.rule_id)
        if row.goal_color not in COLORS:
            raise PredictionError(f"invalid goal color: {row.goal_color}")
        if set(row.roles) != set(COLORS):
            raise PredictionError(f"role map must cover red/blue/green: {row.rule_id}")
        if any(value not in ROLES for value in row.roles.values()):
            raise PredictionError(f"invalid role value: {row.rule_id}")
        for role in ROLES:
            if _role_count(row.roles, role) != 1:
                raise PredictionError(
                    f"each prediction needs exactly one {role}: {row.rule_id}"
                )
        if row.roles[row.goal_color] != "goal":
            raise PredictionError(
                f"goal_color is not the predicted goal: {row.rule_id}"
            )
        if context.sign_side is None:
            if row.sign_clause not in (None, ""):
                raise PredictionError("sign clause must be null when no sign is public")
        else:
            allowed = allowed_sign_clauses(context)
            if row.sign_clause not in allowed:
                raise PredictionError(
                    f"invalid sign clause at side {context.sign_side}: "
                    f"{row.sign_clause!r}"
                )
    missing = [rule for rule in candidate_ids if rule not in seen]
    if missing:
        raise PredictionError(f"missing candidate rules: {missing}")


def allowed_sign_clauses(context: Any) -> tuple[str, ...]:
    if context.sign_side is None:
        return ()
    if context.sign_side == 0:
        # Public side-0 vocabulary.  The 12 development contexts all use side 0,
        # so this audit path never reads the evaluator's rule table.
        return SIDE0_CLAUSES
    return tuple(
        sorted(
            {
                sign_clause(RULE_BY_ID[rule], context.sign_side)
                for rule in context.candidate_rules
                if rule in RULE_BY_ID
            }
        )
    )


def parse_prediction_payload(
    payload: Any,
    context: Any,
) -> PredictionTable:
    if not isinstance(payload, Mapping):
        raise PredictionError("prediction payload must be an object")
    if set(payload) != {"schema_version", "predictions"}:
        raise PredictionError("unexpected top-level prediction fields")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise PredictionError("wrong schema_version")
    rows = payload.get("predictions")
    if not isinstance(rows, list):
        raise PredictionError("predictions must be a list")
    parsed: list[RulePrediction] = []
    allowed_row_keys = {
        "rule_id",
        "goal_color",
        "red_role",
        "blue_role",
        "green_role",
        "sign_clause",
    }
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise PredictionError("prediction row must be an object")
        if set(raw) != allowed_row_keys:
            raise PredictionError(
                "prediction row keys must be exactly " + ", ".join(sorted(allowed_row_keys))
            )
        rule_id = raw["rule_id"]
        if not isinstance(rule_id, str):
            raise PredictionError("rule_id must be a string")
        roles = {
            "red": raw["red_role"],
            "blue": raw["blue_role"],
            "green": raw["green_role"],
        }
        clause = raw["sign_clause"]
        if clause is not None and not isinstance(clause, str):
            raise PredictionError("sign_clause must be a string or null")
        parsed.append(
            RulePrediction(
                rule_id=rule_id,
                goal_color=raw["goal_color"],
                roles=roles,
                sign_clause=clause,
            )
        )
    table = PredictionTable(tuple(parsed))
    validate_table(table, context)
    return table


def public_description_table(
    context: Any,
    *,
    unknown_role: str = "safe",
) -> PredictionTable:
    """Derive a table from public candidate descriptions and syntax only.

    No true goal/hazard/safe field is read from the evaluator table.  A
    description that names only a goal leaves the blue role underdetermined;
    `unknown_role` records the public convention chosen for that missing field.
    The development-context result is invariant between the two conventions
    tested in this audit.
    """

    if unknown_role not in ("safe", "hazard"):
        raise ValueError("unknown_role must be safe or hazard")
    rows: list[RulePrediction] = []
    for item in context.candidate_descriptions():
        rule_id = item["rule_id"]
        description = item["description"].lower()
        goal_match = _GOAL_RE.search(description)
        hazard_match = _HAZARD_RE.search(description)
        if goal_match is None:
            raise PredictionError(f"description does not name a goal: {rule_id}")
        goal = goal_match.group(1)
        hazard = hazard_match.group(1) if hazard_match else None
        roles: dict[str, str] = {}
        for color in COLORS:
            if color == goal:
                roles[color] = "goal"
            elif color == hazard:
                roles[color] = "hazard"
            elif hazard is None and color == "blue":
                roles[color] = unknown_role
            elif hazard is None and color == "green":
                # The schema requires one goal, one hazard, and one safe.
                # When the description leaves the hazard unnamed, the other
                # convention assigns the complementary role to green.
                roles[color] = "hazard" if unknown_role == "safe" else "safe"
            else:
                roles[color] = "safe"
        clause = None
        if context.sign_side == 0:
            if goal == "red":
                clause = SIDE0_CLAUSES[0]
            elif hazard == "red":
                clause = SIDE0_CLAUSES[1]
        elif context.sign_side is not None:
            raise PredictionError(
                "public description parser only freezes side-0 clause syntax"
            )
        rows.append(
            RulePrediction(
                rule_id=rule_id,
                goal_color=goal,
                roles=roles,
                sign_clause=clause,
            )
        )
    table = PredictionTable(tuple(rows))
    validate_table(table, context)
    return table


def exact_outcome_table(context: Any) -> PredictionTable:
    """Privileged upper-bound table.  Never pass this to a VLM or a prompt."""

    rows: list[RulePrediction] = []
    for rule_id in context.candidate_rules:
        rule = RULE_BY_ID[rule_id]
        roles = {color: cell_role(rule, color) for color in COLORS}
        clause = (
            sign_clause(rule, context.sign_side)
            if context.sign_side is not None
            else None
        )
        rows.append(
            RulePrediction(
                rule_id=rule_id,
                goal_color=rule.goal_color,
                roles=roles,
                sign_clause=clause,
            )
        )
    table = PredictionTable(tuple(rows))
    validate_table(table, context)
    return table


def random_outcome_table(
    context: Any,
    *,
    seed: int,
) -> PredictionTable:
    rng = random.Random(seed)
    rows: list[RulePrediction] = []
    clauses = allowed_sign_clauses(context)
    for rule_id in context.candidate_rules:
        goal = rng.choice(COLORS)
        others = [color for color in COLORS if color != goal]
        hazard = rng.choice(others)
        roles = {color: "safe" for color in COLORS}
        roles[goal] = "goal"
        roles[hazard] = "hazard"
        clause = rng.choice(clauses) if clauses else None
        rows.append(
            RulePrediction(
                rule_id=rule_id,
                goal_color=goal,
                roles=roles,
                sign_clause=clause,
            )
        )
    table = PredictionTable(tuple(rows))
    validate_table(table, context)
    return table


def _normalise(weights: Sequence[float]) -> tuple[float, ...]:
    total = float(sum(weights))
    if total <= 0.0:
        raise PredictionError("cannot normalise zero mass")
    return tuple(float(value) / total for value in weights)


def _condition(
    posterior: Sequence[float], likelihoods: Sequence[float]
) -> tuple[float, ...] | None:
    weighted = [
        max(0.0, float(probability)) * max(0.0, float(likelihood))
        for probability, likelihood in zip(posterior, likelihoods)
    ]
    if sum(weighted) <= 0.0:
        return None
    return _normalise(weighted)


def _payoff(context: Any, role: str) -> float:
    if role == "goal":
        return float(context.success_reward)
    if role == "hazard":
        return float(context.hazard_penalty)
    return 0.0


def selector_values(
    context: Any,
    table: PredictionTable,
    *,
    validate: bool = True,
) -> dict[str, float]:
    """Finite-horizon exact expected value using *predicted* outcome roles.

    ``validate=False`` is reserved for visual-benchmark adapters whose sign
    tokens are visual symbols rather than the prose clause vocabulary of the
    original microbenchmark. The recurrence itself is unchanged.
    """

    if validate:
        validate_table(table, context)
    by_rule = table.by_rule()
    rules = tuple(context.candidate_rules)
    n = len(rules)
    p0 = tuple(float(value) for value in context.posterior)
    sign_cost = int(context.costs.sign)
    blue_cost = int(context.costs.blue)
    inspect_error = float(context.inspect_error)

    def commit_value(posterior: Sequence[float]) -> float:
        target_index = max(range(n), key=lambda i: (posterior[i], -i))
        target_rule = rules[target_index]
        target_color = by_rule[target_rule].goal_color
        expected = sum(
            posterior[i] * _payoff(context, by_rule[rule].roles[target_color])
            for i, rule in enumerate(rules)
        )
        steps = int(context.commit_steps_by_rule[target_rule])
        return expected - float(context.step_cost) * steps

    def sign_observations(
        posterior: Sequence[float],
    ) -> list[tuple[str, float]]:
        masses: dict[str, float] = {}
        for mass, rule in zip(posterior, rules):
            if mass <= 0.0:
                continue
            clause = by_rule[rule].sign_clause
            if clause is None:
                raise PredictionError(f"missing sign clause for {rule}")
            masses[clause] = masses.get(clause, 0.0) + mass
        return list(masses.items())

    def blue_observations(
        posterior: Sequence[float],
    ) -> list[tuple[str, float]]:
        masses: dict[str, float] = {}
        for mass, rule in zip(posterior, rules):
            if mass <= 0.0:
                continue
            truth = by_rule[rule].roles["blue"]
            for observed in ROLES:
                likelihood = (
                    1.0 - inspect_error
                    if observed == truth
                    else inspect_error / 2.0
                )
                if likelihood > 0.0:
                    masses[observed] = masses.get(observed, 0.0) + mass * likelihood
        return list(masses.items())

    def condition_sign(
        posterior: Sequence[float], clause: str
    ) -> tuple[float, ...]:
        conditioned = _condition(
            posterior,
            [1.0 if by_rule[rule].sign_clause == clause else 0.0 for rule in rules],
        )
        if conditioned is None:
            raise PredictionError(f"sign clause has zero posterior mass: {clause}")
        return conditioned

    def condition_blue(
        posterior: Sequence[float], observed: str
    ) -> tuple[float, ...]:
        conditioned = _condition(
            posterior,
            [
                1.0 - inspect_error
                if by_rule[rule].roles["blue"] == observed
                else inspect_error / 2.0
                for rule in rules
            ],
        )
        if conditioned is None:
            raise PredictionError(f"blue role has zero posterior mass: {observed}")
        return conditioned

    def value(
        posterior: Sequence[float],
        budget: int,
        sign_used: bool,
        blue_used: bool,
        probes_left: int,
    ) -> float:
        best = commit_value(posterior)
        if probes_left <= 0:
            return best
        if (
            not sign_used
            and context.sign_side is not None
            and budget >= sign_cost
        ):
            probe = -float(sign_cost)
            for clause, mass in sign_observations(posterior):
                probe += mass * value(
                    condition_sign(posterior, clause),
                    budget - sign_cost,
                    True,
                    blue_used,
                    probes_left - 1,
                )
            best = max(best, probe)
        if not blue_used and budget >= blue_cost:
            probe = -float(blue_cost)
            for observed, mass in blue_observations(posterior):
                probe += mass * value(
                    condition_blue(posterior, observed),
                    budget - blue_cost,
                    sign_used,
                    True,
                    probes_left - 1,
                )
            best = max(best, probe)
        return best

    values: dict[str, float] = {"COMMIT": commit_value(p0)}
    if "PROBE_SIGN" in context.feasible_actions():
        total = -float(sign_cost)
        for clause, mass in sign_observations(p0):
            total += mass * value(
                condition_sign(p0, clause),
                int(context.remaining_budget) - sign_cost,
                True,
                bool(context.used_blue),
                int(context.max_probes) - 1,
            )
        values["PROBE_SIGN"] = total
    if "PROBE_BLUE" in context.feasible_actions():
        total = -float(blue_cost)
        for observed, mass in blue_observations(p0):
            total += mass * value(
                condition_blue(p0, observed),
                int(context.remaining_budget) - blue_cost,
                bool(context.used_sign),
                True,
                int(context.max_probes) - 1,
            )
        values["PROBE_BLUE"] = total
    return values


def select_action(context: Any, table: PredictionTable) -> SelectorResult:
    try:
        values = selector_values(context, table)
    except PredictionError as exc:
        return SelectorResult("COMMIT", {}, valid=False, error=str(exc))
    feasible = context.feasible_actions()
    action = max(
        (candidate for candidate in feasible if candidate in values),
        key=lambda candidate: (values[candidate], -TIE_ORDER.index(candidate)),
    )
    return SelectorResult(action, values)


def score_selector_result(
    context: Any,
    label: Any,
    result: SelectorResult,
) -> dict[str, Any]:
    if not result.valid:
        action = "COMMIT"
        invalid = True
        fallback = True
        used_value = float(label.q_commit)
    else:
        action = result.action
        invalid = action not in context.feasible_actions()
        fallback = False
        used_value = float(result.values.get(action, label.q_commit))
    return {
        "context_id": context.context_id,
        "selected_action": action,
        "optimal": bool(action in label.optimal_actions and not invalid),
        "regret": max(0.0, float(label.best_value) - used_value),
        "over_probe": action.startswith("PROBE") and label.best_action == "COMMIT",
        "under_probe": action == "COMMIT" and label.best_action.startswith("PROBE"),
        "invalid": invalid,
        "fallback": fallback,
        "values": dict(result.values),
        "error": result.error,
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if not total:
        return {"n": 0}
    regrets = sorted(float(row["regret"]) for row in rows)
    return {
        "n": total,
        "optimal_action_accuracy": sum(bool(row["optimal"]) for row in rows) / total,
        "mean_regret": sum(regrets) / total,
        "max_regret": max(regrets),
        "invalid_rate": sum(bool(row["invalid"]) for row in rows) / total,
        "fallback_rate": sum(bool(row["fallback"]) for row in rows) / total,
        "over_probe_rate": sum(bool(row["over_probe"]) for row in rows) / total,
        "under_probe_rate": sum(bool(row["under_probe"]) for row in rows) / total,
        "action_counts": {
            action: sum(row["selected_action"] == action for row in rows)
            for action in TIE_ORDER
        },
    }


def swap_roles(table: PredictionTable, rule_id: str, color_a: str, color_b: str) -> PredictionTable:
    """Return a schema-valid intervention table with two roles swapped."""

    rows: list[RulePrediction] = []
    for row in table.rules:
        if row.rule_id != rule_id:
            rows.append(row)
            continue
        roles = dict(row.roles)
        roles[color_a], roles[color_b] = roles[color_b], roles[color_a]
        goal = next(color for color, role in roles.items() if role == "goal")
        rows.append(
            RulePrediction(
                rule_id=row.rule_id,
                goal_color=goal,
                roles=roles,
                sign_clause=row.sign_clause,
            )
        )
    return PredictionTable(tuple(rows))


def table_digest(table: PredictionTable) -> str:
    return hashlib.sha256(
        repr(table.as_payload()).encode("utf-8")
    ).hexdigest()


def prompt_schema_example() -> dict[str, Any]:
    """A public example using a made-up rule id, not a benchmark candidate."""

    return {
        "schema_version": SCHEMA_VERSION,
        "predictions": [
            {
                "rule_id": "candidate_1",
                "goal_color": "red",
                "red_role": "goal",
                "blue_role": "hazard",
                "green_role": "safe",
                "sign_clause": SIDE0_CLAUSES[0],
            }
        ],
    }


def audit_public_parser(
    contexts: Sequence[Any],
    labels: Sequence[Any],
    *,
    unknown_role: str = "safe",
    random_seeds: Sequence[int] = tuple(range(64)),
) -> dict[str, Any]:
    """CPU-only comparison of public parser, exact, random, and baselines."""

    from ruleshift.evaluator.vlm_decision import baseline_predictions

    label_by_id = {label.context_id: label for label in labels}
    exact_rows: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []
    for context in contexts:
        label = label_by_id[context.context_id]
        exact_rows.append(
            score_selector_result(
                context, label, select_action(context, exact_outcome_table(context))
            )
        )
        public_rows.append(
            score_selector_result(
                context,
                label,
                select_action(context, public_description_table(context, unknown_role=unknown_role)),
            )
        )

    random_accuracy: list[float] = []
    random_regret: list[float] = []
    for seed in random_seeds:
        rows = [
            score_selector_result(
                context,
                label_by_id[context.context_id],
                select_action(
                    context,
                    random_outcome_table(
                        context,
                        seed=seed
                        + int(hashlib.sha256(context.context_id.encode()).hexdigest()[:8], 16),
                    ),
                ),
            )
            for context in contexts
        ]
        summary = summarize_rows(rows)
        random_accuracy.append(float(summary["optimal_action_accuracy"]))
        random_regret.append(float(summary["mean_regret"]))

    baseline_summaries: dict[str, Any] = {}
    for name in ("always_commit", "information_gain", "exact"):
        predictions = baseline_predictions(
            _LibraryView(contexts, labels), name, seed=20261126
        )
        rows = []
        for context, prediction in zip(contexts, predictions):
            label = label_by_id[context.context_id]
            action = prediction.action
            rows.append(
                {
                    "selected_action": action,
                    "optimal": action in label.optimal_actions,
                    "regret": max(
                        0.0,
                        float(label.best_value)
                        - float(
                            {
                                "COMMIT": label.q_commit,
                                "PROBE_SIGN": label.q_sign,
                                "PROBE_BLUE": label.q_blue,
                            }.get(action)
                            or label.q_commit
                        ),
                    ),
                    "over_probe": action.startswith("PROBE")
                    and label.best_action == "COMMIT",
                    "under_probe": action == "COMMIT"
                    and label.best_action.startswith("PROBE"),
                    "invalid": False,
                    "fallback": False,
                }
            )
        baseline_summaries[name] = summarize_rows(rows)

    return {
        "n_contexts": len(contexts),
        "public_description_parser": {
            "unknown_role": unknown_role,
            "summary": summarize_rows(public_rows),
            "rows": public_rows,
        },
        "exact_outcomes": {
            "summary": summarize_rows(exact_rows),
            "rows": exact_rows,
        },
        "random_outcomes": {
            "n_seeds": len(random_seeds),
            "mean_optimal_action_accuracy": sum(random_accuracy) / len(random_accuracy),
            "min_optimal_action_accuracy": min(random_accuracy),
            "max_optimal_action_accuracy": max(random_accuracy),
            "mean_mean_regret": sum(random_regret) / len(random_regret),
            "min_mean_regret": min(random_regret),
            "max_mean_regret": max(random_regret),
        },
        "direct_action_baselines": baseline_summaries,
    }


class _LibraryView:
    """Minimal library interface for the frozen baseline helper."""

    def __init__(self, contexts: Sequence[Any], labels: Sequence[Any]) -> None:
        self.contexts = tuple(contexts)
        self.labels = tuple(labels)

    def label_map(self) -> dict[str, Any]:
        return {label.context_id: label for label in self.labels}
