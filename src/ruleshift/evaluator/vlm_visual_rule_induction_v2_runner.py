"""Execute the frozen 36-request v2 visual smoke and score it without repair."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.agents.vlm_backend import ModelRequest, ModelResponse
from ruleshift.evaluator.vlm_visual_audit import check_leakage
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    CANDIDATE_IDS,
    MODEL_ID,
    MODEL_REVISION,
    PREDICTION_SCHEMA_VERSION,
    REQUEST_CAP,
    VisualBundle,
    VisualDecisionContext,
    VisualPrediction,
    artifact_digest,
    canonical_json,
    parse_visual_prediction,
    visual_selector,
)

FROZEN_ARTIFACT_DIGEST = "6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b"
TEXT_ONLY_BLIND_MEAN_REGRET = 1.6228125
EXECUTION_ORDER = ("positive_control", "query", "nuisance_control")
POSITIVE_COUNT = 6
BASE_COUNT = 24
NUISANCE_COUNT = 6
FIELDS = ("goal_color", "red_role", "blue_role", "green_role", "movement", "sign_symbol")


class RunnerError(RuntimeError):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def request_kind(request) -> str:
    if request.kind == "positive_control":
        return "positive_control"
    if request.kind == "nuisance_control":
        return "nuisance_control"
    if request.kind == "query":
        return "query"
    raise RunnerError(f"unknown request kind: {request.kind}")


def context_map(bundle: VisualBundle) -> dict[str, VisualDecisionContext]:
    return {context.context_id: context for context in bundle.all_contexts}


def ordered_requests(bundle: VisualBundle):
    """Return the frozen requests in the authorized execution order."""
    groups: dict[str, list[Any]] = {name: [] for name in EXECUTION_ORDER}
    for request in bundle.requests:
        groups[request_kind(request)].append(request)
    ordered = [item for name in EXECUTION_ORDER for item in groups[name]]
    if len(groups["positive_control"]) != POSITIVE_COUNT:
        raise RunnerError("positive-control count is not six")
    if len(groups["query"]) != BASE_COUNT:
        raise RunnerError("base query count is not 24")
    if len(groups["nuisance_control"]) != NUISANCE_COUNT:
        raise RunnerError("nuisance-control count is not six")
    if len(ordered) != REQUEST_CAP:
        raise RunnerError("execution order does not contain exactly 36 requests")
    return ordered


def build_model_request(request, *, fingerprint_extra: Mapping[str, Any] | None = None) -> ModelRequest:
    """Build a public-only RGB request. The image array is the actual rendered frame."""
    import numpy as np

    public = request.public_payload
    actions = tuple(str(item) for item in public["feasible_actions"])
    candidate_hash = _sha256_text(canonical_json(list(CANDIDATE_IDS)))
    history_hash = _sha256_text("visual-rule-v2-no-public-history")
    image = np.asarray(request.image.convert("RGB"))
    return ModelRequest(
        model_id=MODEL_ID,
        prompt=request.prompt,
        image_hash=request.image_sha256,
        history_hash=history_hash,
        available_actions=actions,
        candidate_hash=candidate_hash,
        decoding_seed=0,
        max_new_tokens=1024,
        prompt_version="visual_rule_v2",
        candidate_rules=CANDIDATE_IDS,
        revision=MODEL_REVISION,
        dtype="nf4_float16_compute",
        backend_id="TRANSFORMERS_FROZEN_QWEN25_VL_NF4",
        do_sample=False,
        device="cuda",
        input_mode="rgb",
        image=image,
    )


def compare_tables(predicted: VisualPrediction, reference: VisualPrediction) -> dict[str, Any]:
    expected = {row["candidate_id"]: row for row in reference.as_payload()["candidates"]}
    actual = {row["candidate_id"]: row for row in predicted.as_payload()["candidates"]}
    fields_correct = 0
    rows_exact = 0
    role_correct = 0
    role_total = 0
    conditional_role_correct = 0
    conditional_role_total = 0
    per_field = {field: 0 for field in FIELDS}
    for candidate_id in CANDIDATE_IDS:
        reference_row = expected[candidate_id]
        predicted_row = actual[candidate_id]
        row_ok = True
        for field in FIELDS:
            fields_correct += int(predicted_row[field] == reference_row[field])
            per_field[field] += int(predicted_row[field] == reference_row[field])
            row_ok = row_ok and predicted_row[field] == reference_row[field]
        for color in ("red", "blue", "green"):
            field = color + "_role"
            role_total += 1
            role_correct += int(predicted_row[field] == reference_row[field])
            if predicted_row["goal_color"] == reference_row["goal_color"]:
                conditional_role_total += 1
                conditional_role_correct += int(predicted_row[field] == reference_row[field])
        rows_exact += int(row_ok)
    return {
        "field_correct": fields_correct,
        "field_total": 36,
        "field_accuracy": fields_correct / 36.0,
        "exact_rows": rows_exact,
        "exact_table": rows_exact == 6,
        "role_correct": role_correct,
        "role_total": role_total,
        "role_accuracy": role_correct / role_total if role_total else None,
        "conditional_role_correct": conditional_role_correct,
        "conditional_role_total": conditional_role_total,
        "conditional_role_accuracy": (
            conditional_role_correct / conditional_role_total if conditional_role_total else None
        ),
        "per_field_correct": per_field,
        "per_field_accuracy": {field: per_field[field] / 6.0 for field in FIELDS},
    }


def evaluate_output(context: VisualDecisionContext, raw_text: str) -> dict[str, Any]:
    parse_error: str | None = None
    parsed: VisualPrediction | None = None
    try:
        parsed = parse_visual_prediction(json.loads(raw_text))
    except Exception as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    selector = None
    table_score = None
    if parsed is not None:
        selector = visual_selector(context.selector_context, parsed)
        table_score = compare_tables(parsed, context.oracle_prediction())
    reference = context.reference
    best = float(reference.best_value)
    worst = min(float(value) for value in reference.values.values())
    parsed_valid = parsed is not None
    selector_valid = bool(selector and selector.valid)
    action = selector.action if selector_valid else None
    if action is not None and action in reference.values:
        regret = max(0.0, best - float(reference.values[action]))
    else:
        regret = max(0.0, best - worst)
    exact_action = bool(action is not None and action == reference.action)
    optimal_action = bool(action is not None and action in reference.optimal_actions)
    return {
        "parsed_valid": parsed_valid,
        "selector_valid": selector_valid,
        "valid_prediction": bool(parsed_valid and selector_valid),
        "parse_error": parse_error,
        "parsed_table": parsed.as_payload() if parsed is not None else None,
        "selector": {
            "selected_action": action,
            "values": dict(selector.values) if selector is not None else {},
            "valid": selector_valid,
            "error": selector.error if selector is not None else "parse failed",
        },
        "table_score": table_score,
        "reference": {
            "action": reference.action,
            "optimal_actions": list(reference.optimal_actions),
            "values": dict(reference.values),
            "best_value": best,
            "runner_up_value": float(reference.runner_up_value),
            "margin": float(reference.margin),
            "worst_feasible_value": worst,
        },
        "exact_action": exact_action,
        "optimal_action": optimal_action,
        "regret": regret,
        "fallback_used": False,
    }


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=True, default=str) + "\n")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")


def _checksums(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "checksums.sha256":
            continue
        rows.append({
            "path": str(path.relative_to(root)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return rows


def preflight(bundle: VisualBundle) -> dict[str, Any]:
    requests = ordered_requests(bundle)
    ids = [request.request_id for request in requests]
    cache_keys = [request.cache_key for request in requests]
    checks: list[dict[str, Any]] = []
    def add(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
    add("frozen_artifact_digest", artifact_digest(bundle) == FROZEN_ARTIFACT_DIGEST, artifact_digest(bundle))
    add("request_count_36", len(requests) == 36, len(requests))
    add("request_ids_unique", len(ids) == len(set(ids)), len(set(ids)))
    add("cache_keys_unique", len(cache_keys) == len(set(cache_keys)), len(set(cache_keys)))
    add("positive_first", all(request_kind(item) == "positive_control" for item in requests[:6]))
    add("base_next", all(request_kind(item) == "query" for item in requests[6:30]))
    add("nuisance_last", all(request_kind(item) == "nuisance_control" for item in requests[30:]))
    for request in requests:
        if _sha256_bytes(request.image_bytes) != request.image_sha256:
            add("image_sha256_" + request.request_id, False)
        if _sha256_text(request.prompt) != request.prompt_sha256:
            add("prompt_sha256_" + request.request_id, False)
        if _sha256_text(canonical_json(dict(request.public_payload))) != request.public_sha256:
            add("public_sha256_" + request.request_id, False)
        if request.as_manifest_row()["authorized"] is not False:
            add("not_authorized_" + request.request_id, False)
    add("all_image_and_prompt_hashes", all(item["passed"] for item in checks if item["name"].startswith(("image_sha256_", "prompt_sha256_", "public_sha256_"))))
    add("no_authorized_manifest_rows", all(row["authorized"] is False for row in (request.as_manifest_row() for request in requests)))
    leakage = check_leakage(bundle)
    add("zero_evaluator_leakage", bool(leakage["passed"]), leakage)
    add("all_public_rows_query", all(context.as_public_manifest_row()["kind"] == "query" for context in bundle.contexts))
    add("reference_isolation", all("reference" not in dict(context.public_payload) for context in bundle.all_contexts))
    return {
        "experiment_id": "vlm_visual_rule_induction_v2",
        "request_count": len(requests),
        "request_ids": ids,
        "checks": checks,
        "leakage": leakage,
        "passed": all(item["passed"] for item in checks),
    }


def _base_metrics(evaluations: Sequence[Mapping[str, Any]], contexts: Mapping[str, VisualDecisionContext]) -> dict[str, Any]:
    base = [row for row in evaluations if row["kind"] == "query"]
    pairs: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in base:
        pairs[contexts[row["context_id"]].pair_id].append(row)
    valid = [row for row in base if row["valid_prediction"]]
    exact_actions = [row for row in base if row["exact_action"]]
    optimal_actions = [row for row in base if row["optimal_action"]]
    exact_tables = [row for row in base if row["table_score"] and row["table_score"]["exact_table"]]
    both_action = sum(1 for rows in pairs.values() if len(rows) == 2 and all(row["exact_action"] for row in rows))
    both_table = sum(1 for rows in pairs.values() if len(rows) == 2 and all(row["table_score"] and row["table_score"]["exact_table"] for row in rows))
    action_classes = {}
    for action in ("COMMIT", "PROBE_SIGN", "PROBE_BLUE"):
        rows = [row for row in base if row["reference"]["action"] == action]
        action_classes[action] = {
            "count": len(rows),
            "exact": sum(1 for row in rows if row["exact_action"]),
            "optimal": sum(1 for row in rows if row["optimal_action"]),
            "accuracy": (sum(1 for row in rows if row["optimal_action"]) / len(rows)) if rows else None,
        }
    total_role_correct = sum((row["table_score"] or {}).get("role_correct", 0) for row in base)
    total_role = sum((row["table_score"] or {}).get("role_total", 0) for row in base)
    cond_correct = sum((row["table_score"] or {}).get("conditional_role_correct", 0) for row in base)
    cond_total = sum((row["table_score"] or {}).get("conditional_role_total", 0) for row in base)
    field_correct = sum((row["table_score"] or {}).get("field_correct", 0) for row in base)
    field_total = sum((row["table_score"] or {}).get("field_total", 0) for row in base)
    regrets = [float(row["regret"]) for row in base]
    tokens_in = sum(int(row.get("input_tokens") or 0) for row in evaluations)
    tokens_out = sum(int(row.get("output_tokens") or 0) for row in evaluations)
    peak_alloc = max([int(row.get("cuda_peak_allocated_bytes") or 0) for row in evaluations] or [0])
    peak_reserved = max([int(row.get("cuda_peak_reserved_bytes") or 0) for row in evaluations] or [0])
    return {
        "count": len(base),
        "valid_structured_outputs": len(valid),
        "parse_valid": sum(1 for row in base if row["parsed_valid"]),
        "exact_actions": len(exact_actions),
        "optimal_actions": len(optimal_actions),
        "exact_action_accuracy": len(exact_actions) / len(base) if base else None,
        "optimal_action_accuracy": len(optimal_actions) / len(base) if base else None,
        "exact_tables": len(exact_tables),
        "exact_table_accuracy": len(exact_tables) / len(base) if base else None,
        "field_accuracy": field_correct / field_total if field_total else None,
        "role_accuracy": total_role_correct / total_role if total_role else None,
        "conditional_object_role_accuracy": cond_correct / cond_total if cond_total else None,
        "mean_regret": sum(regrets) / len(regrets) if regrets else None,
        "max_regret": max(regrets) if regrets else None,
        "paired_count": len(pairs),
        "both_members_exact_action": both_action,
        "both_members_exact_action_rate": both_action / len(pairs) if pairs else None,
        "both_members_exact_table": both_table,
        "both_members_exact_table_rate": both_table / len(pairs) if pairs else None,
        "per_action_class": action_classes,
        "action_distribution": {action: sum(1 for row in base if row["selector"]["selected_action"] == action) for action in ("COMMIT", "PROBE_SIGN", "PROBE_BLUE")},
        "invalid_action_count": sum(1 for row in base if row["selector"]["selected_action"] is None),
        "invalid_parse": sum(1 for row in base if not row["parsed_valid"]),
        "invalid_selector": sum(1 for row in base if row["parsed_valid"] and not row["selector_valid"]),
        "fallback_used": sum(1 for row in base if row["fallback_used"]),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cuda_peak_allocated_bytes": peak_alloc,
        "cuda_peak_reserved_bytes": peak_reserved,
    }


def _control_metrics(evaluations: Sequence[Mapping[str, Any]], kind: str) -> dict[str, Any]:
    rows = [row for row in evaluations if row["kind"] == kind]
    exact = sum(1 for row in rows if row["table_score"] and row["table_score"]["exact_table"] and row["exact_action"] and row["valid_prediction"])
    return {
        "count": len(rows),
        "exact_semantics": exact,
        "passed": exact == len(rows) and len(rows) == 6,
        "rows": [
            {
                "request_id": row["request_id"],
                "action": row["selector"]["selected_action"],
                "reference_action": row["reference"]["action"],
                "exact_action": row["exact_action"],
                "exact_table": bool(row["table_score"] and row["table_score"]["exact_table"]),
                "valid": row["valid_prediction"],
            }
            for row in rows
        ],
    }


def summarize(evaluations: Sequence[Mapping[str, Any]], bundle: VisualBundle, *, status: str, mode: str) -> dict[str, Any]:
    contexts = context_map(bundle)
    base = _base_metrics(evaluations, contexts)
    positive = _control_metrics(evaluations, "positive_control")
    nuisance = _control_metrics(evaluations, "nuisance_control")
    gates = {
        "positive_controls_6_of_6": positive["passed"],
        "valid_structured_outputs_at_least_22_of_24": base["valid_structured_outputs"] >= 22,
        "optimal_actions_at_least_18_of_24": base["optimal_actions"] >= 18,
        "both_members_correct_at_least_8_of_12": base["both_members_exact_action"] >= 8,
        "mean_regret_below_text_only_blind": (base["mean_regret"] is not None and base["mean_regret"] < TEXT_ONLY_BLIND_MEAN_REGRET),
        "nuisance_consistency_at_least_5_of_6": nuisance["exact_semantics"] >= 5,
        "zero_evaluator_leakage": preflight(bundle)["leakage"]["passed"],
    }
    return {
        "experiment_id": "vlm_visual_rule_induction_v2",
        "mode": mode,
        "synthetic_only": mode != "execute",
        "status": status,
        "request_cap": REQUEST_CAP,
        "requests_attempted": len(evaluations),
        "requests_remaining": REQUEST_CAP - len(evaluations),
        "automatic_retries": 0,
        "cache_hits": 0,
        "model_loaded": mode == "execute",
        "positive_controls": positive,
        "nuisance_controls": nuisance,
        "base": base,
        "gates": gates,
        "all_preregistered_gates_passed": all(gates.values()),
        "comparison": {
            "text_only_blind_mean_regret": TEXT_ONLY_BLIND_MEAN_REGRET,
            "delta_regret_vs_text_only_blind": (base["mean_regret"] - TEXT_ONLY_BLIND_MEAN_REGRET) if base["mean_regret"] is not None else None,
            "cv_parser_base_accuracy": 1.0,
            "statement": "CV parser is a baseline, not an oracle; a VLM tie or loss does not establish VLM necessity.",
        },
    }


def execute(
    bundle: VisualBundle,
    backend: Any,
    out_dir: str | Path,
    *,
    mode: str = "execute",
    backend_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the frozen requests once, in order, with no retries or repair."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise RunnerError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    gate = preflight(bundle)
    _write_json(out / "preflight.json", gate)
    if not gate["passed"]:
        raise RunnerError("frozen preflight failed")
    requests = ordered_requests(bundle)
    contexts = context_map(bundle)
    evaluations: list[dict[str, Any]] = []
    status = "RUNNING"
    technical_failure: dict[str, Any] | None = None
    started = time.perf_counter()
    for index, request in enumerate(requests, start=1):
        if len(evaluations) >= REQUEST_CAP:
            technical_failure = {"stage": "request_budget", "error": "request cap exceeded"}
            status = "STOPPED_TECHNICAL"
            break
        context = contexts[request.context_id]
        kind = request_kind(request)
        model_request = build_model_request(request)
        request_row = {
            "call_index": index,
            "request_id": request.request_id,
            "kind": kind,
            "context_id": request.context_id,
            "pair_id": context.pair_id,
            "cache_key": request.cache_key,
            "image_path": request.image_path,
            "image_sha256": request.image_sha256,
            "prompt_sha256": request.prompt_sha256,
            "public_payload_sha256": request.public_sha256,
            "public_payload": dict(request.public_payload),
            "prompt": request.prompt,
            "model_request": {
                "model_id": model_request.model_id,
                "revision": model_request.revision,
                "backend_id": model_request.backend_id,
                "input_mode": model_request.input_mode,
                "image_hash": model_request.image_hash,
                "history_hash": model_request.history_hash,
                "candidate_hash": model_request.candidate_hash,
                "available_actions": list(model_request.available_actions),
                "decoding_seed": model_request.decoding_seed,
                "max_new_tokens": model_request.max_new_tokens,
                "prompt_version": model_request.prompt_version,
                "dtype": model_request.dtype,
                "do_sample": model_request.do_sample,
                "request_fingerprint": model_request.fingerprint(),
            },
        }
        _append_jsonl(out / "raw" / "requests.jsonl", request_row)
        try:
            response: ModelResponse = backend.generate(model_request)
        except Exception as exc:
            technical_failure = {
                "stage": "generate",
                "request_id": request.request_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
            status = "STOPPED_TECHNICAL"
            break
        metadata = dict(getattr(backend, "last_metadata", {}) or {})
        response_row = {
            "call_index": index,
            "request_id": request.request_id,
            "kind": kind,
            "context_id": request.context_id,
            "raw_text": response.text,
            "text_sha256": _sha256_text(response.text),
            "input_tokens": int(response.input_tokens),
            "output_tokens": int(response.output_tokens),
            "latency_ms": float(response.latency_ms),
            "model_id": response.model_id,
            "backend_id": response.backend_id,
            "metadata": metadata,
        }
        _append_jsonl(out / "raw" / "responses.jsonl", response_row)
        if mode == "execute":
            if response.model_id != MODEL_ID or response.backend_id != "TRANSFORMERS_FROZEN_QWEN25_VL_NF4":
                technical_failure = {
                    "stage": "runtime_identity",
                    "request_id": request.request_id,
                    "error": "unexpected model or backend identity",
                    "model_id": response.model_id,
                    "backend_id": response.backend_id,
                }
                status = "STOPPED_TECHNICAL"
                break
            if not metadata.get("image_seen") or not metadata.get("vision_tensor_shape"):
                technical_failure = {
                    "stage": "vision_tensor_preflight",
                    "request_id": request.request_id,
                    "error": "the actual image tensor did not reach the model",
                    "image_seen": metadata.get("image_seen"),
                    "vision_tensor_shape": metadata.get("vision_tensor_shape"),
                }
                status = "STOPPED_TECHNICAL"
                break
        evaluation = evaluate_output(context, response.text)
        evaluation.update({
            "call_index": index,
            "request_id": request.request_id,
            "kind": kind,
            "context_id": request.context_id,
            "pair_id": context.pair_id,
            "cache_key": request.cache_key,
            "input_tokens": int(response.input_tokens),
            "output_tokens": int(response.output_tokens),
            "latency_ms": float(response.latency_ms),
            "gpu_time_s": float(metadata.get("gpu_time_s") or 0.0),
            "cuda_peak_allocated_bytes": int(metadata.get("cuda_peak_allocated_bytes") or 0),
            "cuda_peak_reserved_bytes": int(metadata.get("cuda_peak_reserved_bytes") or 0),
            "image_seen": bool(metadata.get("image_seen")),
            "vision_tensor_shape": metadata.get("vision_tensor_shape"),
            "image_grid_thw": metadata.get("image_grid_thw"),
            "planner_inputs": {
                key: request.public_payload.get(key)
                for key in (
                    "public_map", "agent_position", "candidate_slots", "prior", "posterior",
                    "evidence", "tool_costs", "tool_budget", "spent_units",
                    "remaining_budget", "max_probes", "step_cost", "success_reward",
                    "hazard_penalty", "feasible_actions",
                )
            },
        })
        evaluations.append(evaluation)
        _append_jsonl(out / "evaluations.jsonl", evaluation)
        image_target = out / "images" / Path(request.image_path).name
        image_target.parent.mkdir(parents=True, exist_ok=True)
        image_target.write_bytes(request.image_bytes)
        if kind == "positive_control" and len([row for row in evaluations if row["kind"] == kind]) == POSITIVE_COUNT:
            if not _control_metrics(evaluations, kind)["passed"]:
                status = "POSITIVE_CONTROL_GATE_FAILED"
                break
    if status == "RUNNING":
        status = "COMPLETE"
    summary = summarize(evaluations, bundle, status=status, mode=mode)
    summary["wall_seconds"] = time.perf_counter() - started
    summary["technical_failure"] = technical_failure
    summary["backend_metadata"] = dict(backend_metadata or {})
    summary["execution_order"] = [request.request_id for request in requests[: len(evaluations)]]
    summary["planned_order"] = [request.request_id for request in requests]
    _write_json(out / "run_summary.json", summary)
    checksum_rows = _checksums(out)
    (out / "checksums.sha256").write_text(
        "\n".join(f"{row['sha256']}  {row['path']}" for row in checksum_rows) + "\n",
        encoding="utf-8",
    )
    return summary


def write_json(path: str | Path, value: Any) -> None:
    _write_json(Path(path), value)

