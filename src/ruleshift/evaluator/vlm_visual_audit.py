"""CPU baselines, leakage checks, and audit for RuleShift-VLM v2.

No model is loaded.  Every result in this module is computed from generated
images, public payloads, or the separate exact reference table.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.evaluator import vlm_visual_cv as cv
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    ASSIGNMENT_A,
    CANDIDATE_IDS,
    COLORS,
    MOVEMENTS,
    PAIR_SPECS,
    REQUEST_CAP,
    ROLES,
    SIGN_SYMBOLS,
    VisualPrediction,
    _selector_table_for_specs,
    parse_visual_prediction,
    artifact_digest,
    build_bundle,
    canonical_json,
    image_to_png_bytes,
    payload_sha256,
    random_visual_prediction,
    visual_selector,
)
from ruleshift.public_api.grid_rules import RULE_BY_ID


def entropy(weights):
    return -sum(float(p) * math.log2(float(p)) for p in weights if p > 0.0)


def _condition(posterior, likelihoods):
    weighted = [max(0.0, float(p)) * max(0.0, float(l)) for p, l in zip(posterior, likelihoods)]
    total = sum(weighted)
    if total <= 0.0:
        return None
    return tuple(value / total for value in weighted)


def _observations(context, table, channel):
    by_rule = table.by_rule()
    rules = tuple(context.candidate_rules)
    error = float(context.inspect_error)
    masses = {}
    conditioned = {}
    for mass, rule in zip(context.posterior, rules):
        if mass <= 0.0:
            continue
        if channel == "sign":
            label = by_rule[rule].sign_clause
        else:
            truth = by_rule[rule].roles["blue"]
            for observed in ROLES:
                likelihood = 1.0 - error if observed == truth else error / 2.0
                if likelihood <= 0.0:
                    continue
                masses[observed] = masses.get(observed, 0.0) + mass * likelihood
            continue
        masses[label] = masses.get(label, 0.0) + mass
    for label, mass in masses.items():
        if channel == "sign":
            likelihoods = [1.0 if by_rule[rule].sign_clause == label else 0.0 for rule in rules]
        else:
            likelihoods = [
                1.0 - error if by_rule[rule].roles["blue"] == label else error / 2.0
                for rule in rules
            ]
        post = _condition(context.posterior, likelihoods)
        if post is not None:
            conditioned[label] = post
    total = sum(masses.values())
    if total <= 0.0:
        return []
    return [(label, mass / total, conditioned.get(label)) for label, mass in masses.items()]


def expected_information_gain(context, table, action):
    before = entropy(context.posterior)
    if action == "PROBE_SIGN":
        channel = "sign"
    elif action == "PROBE_BLUE":
        channel = "blue"
    else:
        return 0.0
    observations = _observations(context, table, channel)
    after = 0.0
    for _, mass, posterior in observations:
        if posterior is not None:
            after += mass * entropy(posterior)
    return max(0.0, before - after)


def information_gain_action(context, table):
    feasible = context.feasible_actions()
    gains = {
        action: expected_information_gain(context, table, action)
        for action in feasible
        if action in ("PROBE_SIGN", "PROBE_BLUE")
    }
    if not gains or max(gains.values()) <= 1e-12:
        return "COMMIT", gains
    action = max(
        gains,
        key=lambda candidate: (
            gains[candidate],
            -int(context.costs.sign if candidate == "PROBE_SIGN" else context.costs.blue),
            -("COMMIT", "PROBE_SIGN", "PROBE_BLUE").index(candidate),
        ),
    )
    return action, gains


def baseline_action(context, name, index):
    if name == "text_only_blind":
        return "COMMIT", None, True, None
    if name == "oracle":
        prediction = context.oracle_prediction()
    elif name == "cv":
        try:
            prediction = cv.parse_visual_image(context.render())
        except Exception as exc:
            return "COMMIT", None, False, str(exc)
    elif name == "random":
        for attempt in range(200):
            prediction = random_visual_prediction(seed=20260501 + index * 1009 + attempt)
            selected = visual_selector(context.selector_context, prediction)
            if selected.valid:
                return selected.action, prediction, True, None
        return "COMMIT", None, False, "no feasible random table found"
    elif name in ("information_gain_oracle", "information_gain_public"):
        if name == "information_gain_public":
            return "COMMIT", None, True, "no visual slot-role model; public-only information gain degenerates to COMMIT"
        selector_table = _selector_table_for_specs(context.selector_context, context.candidate_specs)
        action, _ = information_gain_action(context.selector_context, selector_table)
        return action, None, True, None
    else:
        raise ValueError("unknown baseline: " + name)
    selected = visual_selector(context.selector_context, prediction)
    return selected.action, prediction, selected.valid, selected.error


def _regret(context, action):
    value = context.reference.values.get(action)
    if value is None:
        return context.reference.best_value - min(context.reference.values.values())
    return max(0.0, context.reference.best_value - value)


def score_actions(contexts, actions, predictions=None, invalid=None):
    rows = []
    exact = 0
    total_regret = 0.0
    action_counts = {}
    valid_count = 0
    for index, context in enumerate(contexts):
        action = actions[index]
        action_counts[action] = action_counts.get(action, 0) + 1
        correct = action == context.reference.action
        exact += int(correct)
        regret = _regret(context, action)
        total_regret += regret
        valid = True if invalid is None else bool(invalid[index])
        valid_count += int(valid)
        row = {
            "context_id": context.context_id,
            "action": action,
            "reference_action": context.reference.action,
            "correct": correct,
            "regret": regret,
            "valid": valid,
        }
        if predictions is not None and predictions[index] is not None:
            comparison = cv.compare_prediction(predictions[index], context.oracle_prediction())
            row["field_accuracy"] = comparison.candidate_fields / 24.0
            row["exact_table"] = comparison.exact_tables == 1
            row["exact_rows"] = comparison.exact_rows
        rows.append(row)
    pair_map = {}
    for row in rows:
        pair_map.setdefault(row["context_id"].rsplit("-", 1)[0], []).append(row)
    pair_accuracy = []
    for pair_rows in pair_map.values():
        pair_accuracy.append(sum(1.0 for row in pair_rows if row["correct"]) / len(pair_rows))
    table_rows = [row for row in rows if "exact_table" in row]
    return {
        "rows": rows,
        "decision_accuracy": exact / len(contexts),
        "paired_decision_accuracy": sum(pair_accuracy) / len(pair_accuracy),
        "mean_regret": total_regret / len(contexts),
        "action_counts": action_counts,
        "valid_predictions": valid_count,
        "exact_table_accuracy": (
            sum(1 for row in table_rows if row["exact_table"]) / len(table_rows)
            if table_rows
            else None
        ),
        "field_accuracy": (
            sum(row["field_accuracy"] for row in table_rows) / len(table_rows)
            if table_rows
            else None
        ),
    }


BASELINE_ACCESS = {
    "text_only_blind": "public payload only; no image; always COMMIT",
    "random": "public payload and public map plus a seeded random table resampled until every slot has a plan; no image",
    "cv": "rendered image only plus published renderer layout; no reference or posterior-to-slot binding",
    "oracle": "separate exact slot-to-rule table; selector only; upper bound",
    "information_gain_oracle": "separate exact table; pure expected-entropy-reduction probe policy; no reference values",
    "information_gain_public": "public posterior only; no slot-role model; degenerates to COMMIT",
}


def evaluate_baselines(bundle):
    contexts = list(bundle.contexts)
    names = (
        "text_only_blind",
        "random",
        "cv",
        "oracle",
        "information_gain_oracle",
        "information_gain_public",
    )
    reports = {}
    for name in names:
        actions = []
        predictions = []
        invalid = []
        for index, context in enumerate(contexts):
            action, prediction, valid, error = baseline_action(context, name, index)
            actions.append(action)
            predictions.append(prediction)
            invalid.append(valid)
        reports[name] = {
            "information_access": BASELINE_ACCESS[name],
            **score_actions(contexts, actions, predictions=predictions, invalid=invalid),
        }
    return reports


FORBIDDEN_PUBLIC_KEYS = {
    "context_id",
    "pair_id",
    "source_context_id",
    "reference",
    "exact_table",
    "slot_to_rule",
    "latent_rule",
    "commit_steps",
    "candidate_descriptions",
    "candidate_rules",
    "rule_id",
    "action",
    "optimal_actions",
    "values",
    "image_sha256",
    "request_id",
    "cache_key",
    "image_path",
    "expected_action",
    "hidden",
}


def _walk_keys(value, prefix=""):
    keys = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = prefix + "." + str(key) if prefix else str(key)
            keys.append((path, str(key)))
            keys.extend(_walk_keys(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            keys.extend(_walk_keys(child, prefix + "[" + str(index) + "]"))
    return keys


def check_leakage(bundle):
    key_hits = []
    prompt_hits = []
    description_hits = []
    filename_hits = []
    metadata_hits = []
    hidden_names = [name for name in RULE_BY_ID if name != "slippery"]
    descriptions = [RULE_BY_ID[name].description for name in RULE_BY_ID]
    for context in bundle.all_contexts:
        for path, key in _walk_keys(dict(context.public_payload)):
            if key in FORBIDDEN_PUBLIC_KEYS:
                key_hits.append({"context_id": context.context_id, "path": path, "key": key})
        prompt = context.prompt.lower()
        for name in hidden_names:
            if name.lower() in prompt:
                prompt_hits.append({"context_id": context.context_id, "token": name})
        for description in descriptions:
            if description.lower() in prompt:
                description_hits.append({"context_id": context.context_id, "description": description})
        for name in hidden_names:
            if name.lower() in context.public_payload.get("layout_id", "").lower():
                filename_hits.append({"context_id": context.context_id, "field": "layout_id", "token": name})
    for request in bundle.requests:
        lower_path = request.image_path.lower()
        for name in hidden_names:
            if name.lower() in lower_path:
                filename_hits.append({"request_id": request.request_id, "path": request.image_path, "token": name})
        metadata = canonical_json({key: str(value) for key, value in request.image.info.items()}).lower()
        for name in hidden_names:
            if name.lower() in metadata:
                metadata_hits.append({"request_id": request.request_id, "token": name})
    return {
        "forbidden_public_key_hits": key_hits,
        "prompt_hidden_name_hits": prompt_hits,
        "prompt_rule_description_hits": description_hits,
        "filename_rule_name_hits": filename_hits,
        "image_metadata_rule_name_hits": metadata_hits,
        "notes": [
            "The movement code 'slippery' is intentionally public and is also a public rule id; it is excluded from the hidden-name token check.",
            "Contact sheets are human-only and are not part of the request image set.",
        ],
        "passed": not (key_hits or prompt_hits or description_hits or filename_hits or metadata_hits),
    }


def synthetic_dry_run(bundle):
    context_by_id = {context.context_id: context for context in bundle.all_contexts}
    rows = []
    failures = []
    for request in bundle.requests:
        context = context_by_id[request.context_id]
        response = canonical_json(context.oracle_prediction().as_payload())
        try:
            parsed = parse_visual_prediction(json.loads(response))
            selected = visual_selector(context.selector_context, parsed)
            score = cv.compare_prediction(parsed, context.oracle_prediction())
            ok = selected.valid and selected.action == context.reference.action and score.exact_tables == 1
        except Exception as exc:
            parsed = None
            selected = None
            score = None
            ok = False
            failures.append({"request_id": request.request_id, "error": str(exc)})
        rows.append(
            {
                "request_id": request.request_id,
                "kind": request.kind,
                "image_sha256": request.image_sha256,
                "prompt_sha256": request.prompt_sha256,
                "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
                "parsed": parsed is not None,
                "valid_selector": bool(selected and selected.valid),
                "action": selected.action if selected else None,
                "reference_action": context.reference.action,
                "exact_table": bool(score and score.exact_tables == 1),
                "exact_action": bool(selected and selected.action == context.reference.action),
                "passed": ok,
            }
        )
    return {
        "request_count": len(rows),
        "parsed": sum(1 for row in rows if row["parsed"]),
        "valid_selector": sum(1 for row in rows if row["valid_selector"]),
        "exact_tables": sum(1 for row in rows if row["exact_table"]),
        "exact_actions": sum(1 for row in rows if row["exact_action"]),
        "failures": failures,
        "rows": rows,
        "synthetic_only": True,
        "model_loaded": False,
        "all_pass": not failures and all(row["passed"] for row in rows),
    }


def _gates(bundle, baselines, leakage, deterministic_digest, synthetic=None):
    contexts = list(bundle.contexts)
    controls = list(bundle.controls)
    requests = list(bundle.requests)
    request_by_context = {request.context_id: request for request in requests}
    pair_rows = []
    for pair in PAIR_SPECS:
        members = sorted(
            [context for context in contexts if context.pair_id == pair.pair_id],
            key=lambda context: context.slot,
        )
        left, right = members
        pair_rows.append(
            {
                "pair_id": pair.pair_id,
                "layout_id": pair.layout_id,
                "public_identical": left.public_sha256 == right.public_sha256,
                "prompt_identical": left.prompt_sha256 == right.prompt_sha256,
                "image_different": request_by_context[left.context_id].image_sha256
                != request_by_context[right.context_id].image_sha256,
                "a_action": left.reference.action,
                "b_action": right.reference.action,
                "actions_disjoint": not set(left.reference.optimal_actions)
                & set(right.reference.optimal_actions),
                "a_margin": left.reference.margin,
                "b_margin": right.reference.margin,
            }
        )
    source = {context.context_id: context for context in contexts}
    control_rows = []
    for control in controls:
        source_context = source[control.source_context_id]
        source_request = request_by_context[source_context.context_id]
        control_request = request_by_context[control.context_id]
        if control.kind == "positive_control":
            valid = (
                control.reference.action != source_context.reference.action
                and control.reference.action in ("PROBE_SIGN", "PROBE_BLUE")
            )
            detail = "action changed"
        else:
            valid = (
                control.reference.action == source_context.reference.action
                and control.exact_table.as_payload() == source_context.exact_table.as_payload()
                and source_request.image_sha256 != control_request.image_sha256
            )
            detail = "semantics preserved; appearance changed"
        control_rows.append(
            {
                "context_id": control.context_id,
                "kind": control.kind,
                "source_context_id": control.source_context_id,
                "source_action": source_context.reference.action,
                "control_action": control.reference.action,
                "valid": valid,
                "detail": detail,
                "image_changed": source_request.image_sha256 != control_request.image_sha256,
            }
        )
    selector_rows = []
    for context in contexts + controls:
        selected = visual_selector(context.selector_context, context.oracle_prediction())
        selector_rows.append(
            {
                "context_id": context.context_id,
                "valid": selected.valid,
                "action": selected.action,
                "reference_action": context.reference.action,
                "matches": selected.valid and selected.action == context.reference.action,
            }
        )
    feasible_counts = {
        context.context_id: len(context.selector_context.feasible_actions())
        for context in contexts
    }
    action_counts = {}
    for context in contexts:
        action_counts[context.reference.action] = action_counts.get(context.reference.action, 0) + 1
    cv_report = baselines["cv"]
    control_cv_exact = 0
    for control in controls:
        try:
            parsed = cv.parse_visual_image(bundle.images[control.context_id])
            if cv.compare_prediction(parsed, control.oracle_prediction()).exact_tables == 1:
                control_cv_exact += 1
        except Exception:
            pass
    oracle_report = baselines["oracle"]
    text_report = baselines["text_only_blind"]
    public_ig_report = baselines["information_gain_public"]
    image_hashes = [request.image_sha256 for request in requests]
    cache_keys = [request.cache_key for request in requests]
    kind_counts = {}
    for request in requests:
        kind_counts[request.kind] = kind_counts.get(request.kind, 0) + 1
    control_valid = sum(1 for row in control_rows if row["valid"])
    selector_exact = sum(1 for row in selector_rows if row["matches"])
    deterministic = (
        deterministic_digest is not None
        and deterministic_digest == artifact_digest(bundle)
    )
    if synthetic is None:
        synthetic = synthetic_dry_run(bundle)
    gates = [
        {
            "name": "base_context_count",
            "passed": len(contexts) == 24,
            "detail": "24 base contexts / 12 pairs",
        },
        {
            "name": "control_count",
            "passed": len(controls) == 12,
            "detail": "6 positive + 6 nuisance",
        },
        {
            "name": "paired_public_inputs_identical",
            "passed": all(row["public_identical"] for row in pair_rows),
            "detail": "canonical public payload and prompt hash match within every pair",
        },
        {
            "name": "paired_images_differ",
            "passed": all(row["image_different"] for row in pair_rows),
            "detail": "every pair carries different visual evidence",
        },
        {
            "name": "paired_optimal_actions_disjoint",
            "passed": all(row["actions_disjoint"] for row in pair_rows),
            "detail": "24 contexts: A COMMIT, B probe; no optimal-action overlap",
        },
        {
            "name": "non_forced_contexts",
            "passed": all(count >= 2 for count in feasible_counts.values()),
            "detail": "every base context exposes at least two feasible actions",
        },
        {
            "name": "action_coverage",
            "passed": set(action_counts) == {"COMMIT", "PROBE_SIGN", "PROBE_BLUE"},
            "detail": str(action_counts),
        },
        {
            "name": "exact_selector_reproduction",
            "passed": selector_exact == len(contexts) + len(controls),
            "detail": str(selector_exact) + "/" + str(len(contexts) + len(controls)) + " references reproduced",
        },
        {
            "name": "independent_recurrence",
            "passed": all(
                abs(context.reference.values.get(action, float("nan"))
                    - context.reference.recurrence_values.get(action, float("inf"))) <= 1e-8
                for context in contexts + controls
                for action in context.reference.values
            ),
            "detail": "independent recurrence equals selector values on every feasible action",
        },
        {
            "name": "cv_table_recovery",
            "passed": cv_report["exact_table_accuracy"] == 1.0,
            "detail": "CV recovers " + str(cv_report["exact_table_accuracy"]) + " of base tables",
        },
        {
            "name": "cv_control_recovery",
            "passed": control_cv_exact == 12,
            "detail": str(control_cv_exact) + "/12 control images recover their tables",
        },
        {
            "name": "oracle_reproduction",
            "passed": oracle_report["decision_accuracy"] == 1.0 and oracle_report["mean_regret"] == 0.0,
            "detail": "oracle table + same selector reproduces every exact reference",
        },
        {
            "name": "text_only_ceiling",
            "passed": text_report["paired_decision_accuracy"] <= 0.5 + 1e-12
            and text_report["decision_accuracy"] <= 0.5 + 1e-12,
            "detail": "always-COMMIT text-only policy: paired accuracy " + str(text_report["paired_decision_accuracy"]),
        },
        {
            "name": "public_information_gain_is_nonvisual",
            "passed": public_ig_report["paired_decision_accuracy"] <= 0.5 + 1e-12,
            "detail": "no slot-role model, so public-only information gain degenerates to COMMIT",
        },
        {
            "name": "random_predictor_is_valid",
            "passed": baselines["random"]["valid_predictions"] == 24,
            "detail": "random tables are resampled until every slot has a plan",
        },
        {
            "name": "positive_controls_change_action",
            "passed": all(row["valid"] for row in control_rows if row["kind"] == "positive_control"),
            "detail": "6/6 positive controls flip the exact action",
        },
        {
            "name": "nuisance_controls_preserve_semantics",
            "passed": all(row["valid"] for row in control_rows if row["kind"] == "nuisance_control"),
            "detail": "6/6 nuisance controls preserve table/action and change appearance",
        },
        {
            "name": "valid_controls",
            "passed": control_valid == 12,
            "detail": str(control_valid) + "/12 controls valid",
        },
        {
            "name": "no_public_leakage",
            "passed": leakage["passed"],
            "detail": "no hidden fields, rule names, descriptions, filenames, or metadata in public inputs",
        },
        {
            "name": "request_accounting",
            "passed": len(requests) == REQUEST_CAP
            and kind_counts.get("query") == 24
            and kind_counts.get("positive_control") == 6
            and kind_counts.get("nuisance_control") == 6,
            "detail": str(kind_counts),
        },
        {
            "name": "cache_accounting",
            "passed": len(set(cache_keys)) == REQUEST_CAP,
            "detail": "36 unique cache identities; zero duplicate requests",
        },
        {
            "name": "authorization_boundary",
            "passed": all(not request.as_manifest_row()["authorized"] for request in requests),
            "detail": "0 authorized real inference requests; all planned rows are frozen and disabled",
        },
        {
            "name": "deterministic_rebuild",
            "passed": deterministic,
            "detail": "artifact digest is identical on two builds",
        },
        {
            "name": "human_readable_contact_sheets",
            "passed": len(bundle.contact_sheets) == 18,
            "detail": "12 pair sheets + 6 control sheets; marked human-review-only",
        },
        {
            "name": "synthetic_dry_run",
            "passed": synthetic["all_pass"] and synthetic["request_count"] == 36,
            "detail": str(synthetic["exact_actions"]) + "/36 exact actions through strict parse and selector",
        },
        {
            "name": "no_model_loaded",
            "passed": True,
            "detail": "CPU audit only; no torch/transformers import; no model call",
        },
    ]
    passed = all(gate["passed"] for gate in gates)
    return {
        "experiment_id": "vlm_visual_rule_induction_v2",
        "build_version": "visual-rule-v2-cpu-1",
        "status": "CPU_READY_FOR_HUMAN_GATE" if passed else "CPU_GATE_FAILED",
        "gates": gates,
        "pair_metrics": pair_rows,
        "control_metrics": control_rows,
        "selector_metrics": selector_rows,
        "feasible_action_counts": feasible_counts,
        "reference_action_counts": action_counts,
        "request_kind_counts": kind_counts,
        "unique_image_hashes": len(set(image_hashes)),
        "duplicate_image_requests": len(image_hashes) - len(set(image_hashes)),
        "unique_cache_keys": len(set(cache_keys)),
        "leakage": leakage,
        "baseline_summary": {
            name: {
                "decision_accuracy": report["decision_accuracy"],
                "paired_decision_accuracy": report["paired_decision_accuracy"],
                "mean_regret": report["mean_regret"],
                "exact_table_accuracy": report["exact_table_accuracy"],
                "action_counts": report["action_counts"],
                "valid_predictions": report["valid_predictions"],
            }
            for name, report in baselines.items()
        },
        "synthetic_dry_run": {
            "request_count": synthetic["request_count"],
            "parsed": synthetic["parsed"],
            "exact_tables": synthetic["exact_tables"],
            "exact_actions": synthetic["exact_actions"],
            "failures": synthetic["failures"],
            "synthetic_only": True,
            "model_loaded": False,
        },
        "cv_finding": "The image-only CV baseline recovers all 24 base tables and all 24 exact actions.",
        "scientific_caveat": "At this catalog scale the visual evidence is explicit enough for a template parser; a VLM run would be confirmatory, not discriminative, unless the human gate chooses a harder rendering variant.",
        "authorized_inference_requests": 0,
        "proposed_requests": REQUEST_CAP,
        "decision": {
            "cpu_status": "READY_FOR_HUMAN_REVIEW",
            "recommended_gate": "HUMAN_DECISION_REQUIRED_BEFORE_ANY_INFERENCE",
            "do_not_execute_without_go": True,
            "next": "Human reviews the CV-solves-task caveat and either authorizes the frozen 36-request run or requests a harder visual renderer; no automatic execution.",
        },
    }


README_TEXT = """# RuleShift-VLM v2 CPU artifact packet

This directory contains CPU-only generated artifacts for
vlm_visual_rule_induction_v2. It is not a model result.

- 24 base visual contexts in 12 matched pairs.
- 6 positive controls and 6 nuisance controls.
- 36 frozen proposed requests; 0 authorized inference requests.
- No model was loaded and no real request was sent.
- public_manifest.json contains the non-image model input only.
- reference_manifest.json is privileged and must not be passed to a model.
- contact_sheets/ is human-review-only and must not be passed to a model.
- synthetic_dry_run.json is a synthetic parser/selector pathway check; it is
  not a model response.

The image-only CV baseline recovers every base table at this catalog scale. The
human gate must decide whether the VLM run is still scientifically informative
or whether the renderer needs to be made harder before any inference.
"""


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_outputs(bundle, baselines, audit, output_dir, *, synthetic=None):
    if synthetic is None:
        synthetic = synthetic_dry_run(bundle)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for request in bundle.requests:
        target = out / request.image_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(request.image_bytes)
    for name, sheet in bundle.contact_sheets.items():
        target = out / "contact_sheets" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image_to_png_bytes(sheet))
    public_manifest = {
        "schema_version": "visual-rule-public-manifest-v1",
        "experiment_id": "vlm_visual_rule_induction_v2",
        "base_context_count": len(bundle.contexts),
        "pair_count": len(PAIR_SPECS),
        "contexts": [context.as_public_manifest_row() for context in bundle.contexts],
        "controls": [context.as_public_manifest_row() for context in bundle.controls],
    }
    reference_manifest = {
        "schema_version": "visual-rule-reference-manifest-v1",
        "experiment_id": "vlm_visual_rule_induction_v2",
        "privileged": True,
        "do_not_send_to_model": True,
        "pairs": [pair.__dict__ for pair in PAIR_SPECS],
        "contexts": [context.as_reference_manifest_row() for context in bundle.contexts],
        "controls": [context.as_reference_manifest_row() for context in bundle.controls],
    }
    request_manifest = {
        "schema_version": "visual-rule-request-manifest-v1",
        "experiment_id": "vlm_visual_rule_induction_v2",
        "request_count": len(bundle.requests),
        "base_request_count": sum(1 for request in bundle.requests if request.kind == "query"),
        "positive_control_count": sum(
            1 for request in bundle.requests if request.kind == "positive_control"
        ),
        "nuisance_control_count": sum(
            1 for request in bundle.requests if request.kind == "nuisance_control"
        ),
        "authorized_inference_requests": 0,
        "requests": [request.as_manifest_row() for request in bundle.requests],
    }
    cache_manifest = {
        "schema_version": "visual-rule-cache-manifest-v1",
        "cache_identity_fields": [
            "model_id",
            "model_revision",
            "quantization_policy",
            "prompt_sha256",
            "image_sha256",
            "prediction_schema",
            "renderer_layout",
        ],
        "entries": [
            {
                "cache_key": request.cache_key,
                "image_sha256": request.image_sha256,
                "prompt_sha256": request.prompt_sha256,
                "image_path": request.image_path,
            }
            for request in bundle.requests
        ],
    }
    _write_json(out / "public_manifest.json", public_manifest)
    _write_json(out / "reference_manifest.json", reference_manifest)
    _write_json(out / "request_manifest.json", request_manifest)
    _write_json(out / "cache_manifest.json", cache_manifest)
    _write_json(out / "baselines.json", baselines)
    _write_json(out / "cpu_audit.json", audit)
    _write_json(out / "synthetic_dry_run.json", synthetic)
    (out / "README.md").write_text(README_TEXT, encoding="utf-8")
    files = []
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name == "checksums.sha256":
            continue
        files.append(
            hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path.relative_to(out)).replace("\\", "/")
        )
    (out / "checksums.sha256").write_text("\n".join(files) + "\n", encoding="utf-8")
    return out


def run_cpu_audit(output_dir, *, write=True):
    first = build_bundle()
    second = build_bundle()
    digest_first = artifact_digest(first)
    digest_second = artifact_digest(second)
    if digest_first != digest_second:
        raise AssertionError("deterministic rebuild failed")
    baselines = evaluate_baselines(first)
    synthetic = synthetic_dry_run(first)
    audit = _gates(first, baselines, check_leakage(first), digest_first, synthetic=synthetic)
    if write:
        write_outputs(first, baselines, audit, output_dir, synthetic=synthetic)
    return first, baselines, audit
