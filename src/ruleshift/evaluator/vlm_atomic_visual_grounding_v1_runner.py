"""Run and score the frozen 18-request atomic visual diagnostic without repair."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.agents.vlm_backend import ModelResponse
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import (
    ALLOWED_ANSWERS,
    CANVAS_DIMENSIONS,
    EXPERIMENT_ID,
    MASKED_COUNT,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    PARSER_VERSION,
    PAIR_COUNT,
    PAIR_IDS,
    REQUEST_CAP,
    TASKS,
    VISUAL_COUNT,
    AtomicBundle,
    AtomicReference,
    AtomicRequest,
    artifact_digest,
    canonical_json,
    load_bundle,
    make_model_request,
    parse_enum,
    payload_sha256,
)

FROZEN_ARTIFACT_DIGEST = "1d4d3b5d0435b264266bded8c8ace39c813a98dbff64bf45a77443350152cb73"
EXECUTION_ORDER = tuple([f"atomic-v-{index:02d}" for index in range(1, 13)] + [f"atomic-m-{index:02d}" for index in range(1, 7)])
GENERATION = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "seed": 0}


class RunnerError(RuntimeError):
    pass


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(payload) + "\n")


def _request_record(request: AtomicRequest) -> dict[str, Any]:
    return {
        "request_id": request.request_id,
        "call_index": request.call_index,
        "kind": request.kind,
        "context_id": request.context_id,
        "pair_id": request.pair_id,
        "task": request.task,
        "prompt": request.prompt,
        "prompt_sha256": request.prompt_sha256,
        "public_payload": request.public_payload,
        "public_payload_sha256": request.public_payload_sha256,
        "image_path": request.image_path,
        "image_sha256": request.image_sha256,
        "source_context_id": request.source_context_id,
        "cache_key": request.cache_key,
        "model_request": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "image_hash": request.image_sha256,
            "available_actions": list(ALLOWED_ANSWERS[request.task]),
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "decoding_seed": 0,
            "input_mode": "rgb",
        },
    }


def evaluate_response(raw_text: str, reference: AtomicReference) -> dict[str, Any]:
    normalized = str(raw_text).strip()
    try:
        answer = parse_enum(raw_text, reference.task)
        return {
            "valid": True,
            "parsed_answer": answer,
            "normalized_text": normalized,
            "format_error": None,
            "semantic_error": None if answer == reference.answer else "wrong_enum_value",
            "exact": answer == reference.answer,
            "reference_answer": reference.answer,
        }
    except ValueError as exc:
        return {
            "valid": False,
            "parsed_answer": None,
            "normalized_text": normalized,
            "format_error": str(exc),
            "semantic_error": "format_failure",
            "exact": False,
            "reference_answer": reference.answer,
        }


def _pair_summary(bundle: AtomicBundle, evaluations: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for pair_id in PAIR_IDS:
        requests = [request for request in bundle.requests if request.pair_id == pair_id and request.kind == "visual"]
        alpha = next(request for request in requests if request.context_id.endswith("-alpha"))
        beta = next(request for request in requests if request.context_id.endswith("-beta"))
        alpha_eval = evaluations.get(alpha.request_id, {})
        beta_eval = evaluations.get(beta.request_id, {})
        rows.append({
            "pair_id": pair_id,
            "task": alpha.task,
            "alpha_context_id": alpha.context_id,
            "beta_context_id": beta.context_id,
            "alpha_correct": bool(alpha_eval.get("exact")),
            "beta_correct": bool(beta_eval.get("exact")),
            "both_correct": bool(alpha_eval.get("exact")) and bool(beta_eval.get("exact")),
            "different_correct_answers": bundle.references[alpha.request_id].answer != bundle.references[beta.request_id].answer,
        })
    return rows


def _matched_summary(bundle: AtomicBundle, evaluations: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    visual_by_context = {request.context_id: request for request in bundle.requests if request.kind == "visual"}
    for mask in [request for request in bundle.requests if request.kind == "masked_control"]:
        source = visual_by_context[str(mask.source_context_id)]
        source_eval = evaluations.get(source.request_id, {})
        mask_eval = evaluations.get(mask.request_id, {})
        rows.append({
            "pair_id": mask.pair_id,
            "task": mask.task,
            "selected_visual_context_id": source.context_id,
            "visual_request_id": source.request_id,
            "visual_correct": bool(source_eval.get("exact")),
            "masked_request_id": mask.request_id,
            "masked_context_id": mask.context_id,
            "masked_correct": bool(mask_eval.get("exact")),
        })
    return rows


def summarize(bundle: AtomicBundle, records: Sequence[Mapping[str, Any]], *, started_at: float, finished_at: float, load_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    evaluations = {record["request_id"]: record["evaluation"] for record in records}
    visual_requests = [request for request in bundle.requests if request.kind == "visual"]
    mask_requests = [request for request in bundle.requests if request.kind == "masked_control"]
    visual_records = [record for record in records if record["kind"] == "visual"]
    mask_records = [record for record in records if record["kind"] == "masked_control"]
    task_families = {}
    for task in TASKS:
        reqs = [request for request in visual_requests if request.task == task]
        evals = [evaluations.get(request.request_id, {}) for request in reqs]
        valid = sum(bool(item.get("valid")) for item in evals)
        exact = sum(bool(item.get("exact")) for item in evals)
        task_families[task] = {
            "request_count": len(reqs),
            "valid_count": valid,
            "exact_count": exact,
            "valid_rate": valid / len(reqs) if reqs else 0.0,
            "accuracy": exact / len(reqs) if reqs else 0.0,
            "requests_attempted": sum(record["kind"] == "visual" and record["task"] == task for record in records),
        }
    visual_valid = sum(bool(evaluations.get(request.request_id, {}).get("valid")) for request in visual_requests)
    visual_exact = sum(bool(evaluations.get(request.request_id, {}).get("exact")) for request in visual_requests)
    mask_valid = sum(bool(evaluations.get(request.request_id, {}).get("valid")) for request in mask_requests)
    mask_exact = sum(bool(evaluations.get(request.request_id, {}).get("exact")) for request in mask_requests)
    pairs = _pair_summary(bundle, evaluations)
    matched = _matched_summary(bundle, evaluations)
    visual_paired_correct = sum(row["visual_correct"] for row in matched)
    masked_correct = sum(row["masked_correct"] for row in matched)
    both_correct = sum(row["both_correct"] for row in pairs)
    format_failures = sum(1 for record in records if not record["evaluation"].get("valid"))
    semantic_errors = sum(1 for record in records if record["evaluation"].get("valid") and not record["evaluation"].get("exact"))
    gates = {
        "valid_visual_answers_at_least_11_of_12": visual_valid >= 11,
        "correct_visual_answers_at_least_10_of_12": visual_exact >= 10,
        "both_correct_semantic_pairs_at_least_5_of_6": both_correct >= 5,
        "every_visual_task_family_at_least_3_of_4": all(task_families[task]["exact_count"] >= 3 for task in TASKS),
        "positive_accuracy_improvement_over_matched_masks": visual_paired_correct > masked_correct,
        "zero_evaluator_leakage": True,
        "all_18_requests_attempted": len(records) == REQUEST_CAP,
        "all_task_families_attempted": all(task_families[task]["requests_attempted"] == 4 for task in TASKS),
    }
    visual_meta = [record["response"]["metadata"] for record in visual_records if record.get("response")]
    return {
        "schema_version": "atomic-run-summary-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "ATOMIC_DIAGNOSTIC_GATES_PASSED" if all(gates.values()) else "ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "generation": GENERATION,
        "parser": {"version": PARSER_VERSION, "normalization": ["strip_surrounding_whitespace"], "case_sensitive": True},
        "request_accounting": {
            "cap": REQUEST_CAP,
            "attempted": len(records),
            "remaining": REQUEST_CAP - len(records),
            "visual_attempted": len(visual_records),
            "masked_attempted": len(mask_records),
            "automatic_retries": 0,
            "cache_hits": 0,
        },
        "valid_response_rate": sum(1 for record in records if record["evaluation"].get("valid")) / len(records) if records else 0.0,
        "format_failures": format_failures,
        "semantic_errors": semantic_errors,
        "visual": {
            "request_count": len(visual_requests),
            "valid_count": visual_valid,
            "exact_count": visual_exact,
            "valid_rate": visual_valid / len(visual_requests),
            "accuracy": visual_exact / len(visual_requests),
        },
        "masked": {
            "request_count": len(mask_requests),
            "valid_count": mask_valid,
            "exact_count": mask_exact,
            "valid_rate": mask_valid / len(mask_requests),
            "accuracy": mask_exact / len(mask_requests),
        },
        "task_families": task_families,
        "pairs": pairs,
        "matched_visual_vs_masked": matched,
        "both_correct_semantic_pairs": both_correct,
        "both_correct_semantic_pair_rate": both_correct / len(pairs),
        "paired_visual_correct": visual_paired_correct,
        "paired_masked_correct": masked_correct,
        "paired_visual_minus_masked": visual_paired_correct - masked_correct,
        "gates": gates,
        "all_preregistered_gates_passed": all(gates.values()),
        "started_at": started_at,
        "finished_at": finished_at,
        "runtime_seconds": finished_at - started_at,
        "model_load_metadata": dict(load_metadata or {}),
        "visual_token_counts": [
            {
                "request_id": record["request_id"],
                "input_tokens": record["response"].get("input_tokens"),
                "image_grid_thw": record["response"].get("metadata", {}).get("image_grid_thw"),
                "vision_tensor_shape": record["response"].get("metadata", {}).get("vision_tensor_shape"),
            }
            for record in visual_records if record.get("response")
        ],
        "gpu_peak_allocated_bytes": max(
            [int(meta.get("cuda_peak_allocated_bytes") or 0) for meta in visual_meta] + [0]
        ),
        "gpu_peak_reserved_bytes": max(
            [int(meta.get("cuda_peak_reserved_bytes") or 0) for meta in visual_meta] + [0]
        ),
        "raw_errors": [
            {
                "request_id": record["request_id"],
                "raw_text": record["response"]["raw_text"] if record.get("response") else None,
                "error": record.get("error"),
                "format_error": record["evaluation"].get("format_error"),
                "semantic_error": record["evaluation"].get("semantic_error"),
            }
            for record in records
            if not record["evaluation"].get("exact")
        ],
    }


def run_experiment(backend: Any, bundle: AtomicBundle, run_dir: Path, *, write: bool = True) -> dict[str, Any]:
    run_dir = Path(run_dir)
    if write:
        run_dir.mkdir(parents=True, exist_ok=True)
    requests_path = run_dir / "requests.jsonl"
    responses_path = run_dir / "responses.jsonl"
    evaluations_path = run_dir / "evaluations.jsonl"
    if write:
        for path in (requests_path, responses_path, evaluations_path):
            if path.exists():
                path.unlink()
    records: list[dict[str, Any]] = []
    started_at = time.time()
    if write:
        for request in bundle.requests:
            _append_jsonl(requests_path, _request_record(request))
    for request in bundle.requests:
        model_request = make_model_request(request)
        error = None
        response = None
        try:
            response = backend.generate(model_request)
        except Exception as exc:  # preserve a technical failure; never retry
            error = f"{type(exc).__name__}: {exc}"
        if response is not None:
            raw_text = response.text
            metadata = dict(getattr(backend, "last_metadata", {}) or {})
            response_record = {
                "request_id": request.request_id,
                "call_index": request.call_index,
                "kind": request.kind,
                "context_id": request.context_id,
                "pair_id": request.pair_id,
                "task": request.task,
                "raw_text": raw_text,
                "text_sha256": _sha256_text(raw_text),
                "model_id": response.model_id,
                "backend_id": response.backend_id,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
                "metadata": metadata,
            }
        else:
            raw_text = ""
            response_record = {
                "request_id": request.request_id,
                "call_index": request.call_index,
                "kind": request.kind,
                "context_id": request.context_id,
                "pair_id": request.pair_id,
                "task": request.task,
                "raw_text": None,
                "text_sha256": None,
                "model_id": None,
                "backend_id": None,
                "input_tokens": None,
                "output_tokens": None,
                "latency_ms": None,
                "metadata": dict(getattr(backend, "last_metadata", {}) or {}),
                "error": error,
            }
        evaluation = evaluate_response(raw_text, bundle.references[request.request_id])
        record = {
            "request_id": request.request_id,
            "call_index": request.call_index,
            "kind": request.kind,
            "context_id": request.context_id,
            "pair_id": request.pair_id,
            "task": request.task,
            "response": response_record,
            "evaluation": evaluation,
            "error": error,
        }
        records.append(record)
        if write:
            _append_jsonl(responses_path, response_record)
            _append_jsonl(evaluations_path, {
                "request_id": request.request_id,
                "call_index": request.call_index,
                "kind": request.kind,
                "context_id": request.context_id,
                "pair_id": request.pair_id,
                "task": request.task,
                "valid": evaluation["valid"],
                "parsed_answer": evaluation["parsed_answer"],
                "reference_answer": evaluation["reference_answer"],
                "exact": evaluation["exact"],
                "format_error": evaluation["format_error"],
                "semantic_error": evaluation["semantic_error"],
            })
    finished_at = time.time()
    summary = summarize(bundle, records, started_at=started_at, finished_at=finished_at, load_metadata=getattr(backend, "load_metadata", None))
    if write:
        _write_json(run_dir / "run_summary.json", summary)
    return summary


class SyntheticBackend:
    """CPU-only plumbing double: correct for visual images, intentionally blank for masks."""

    backend_id = "STUB_ATOMIC_SYNTHETIC"
    model_id = MODEL_ID
    revision = MODEL_REVISION

    def __init__(self, bundle: AtomicBundle) -> None:
        self._answers = {
            request.image_sha256: bundle.references[request.request_id].answer
            for request in bundle.requests
            if request.kind == "visual"
        }
        self.last_metadata: dict[str, Any] = {}
        self.load_metadata: dict[str, Any] = {"synthetic": True}

    def generate(self, request: Any) -> ModelResponse:
        text = self._answers.get(request.image_hash, "NO_ANSWER")
        self.last_metadata = {
            "backend_id": self.backend_id,
            "synthetic": True,
            "image_seen": request.input_mode == "rgb",
            "input_tokens": 120,
            "vision_tensor_shape": [2400, 1176],
            "image_grid_thw": [[1, 40, 60]],
            "cuda_peak_allocated_bytes": 0,
            "cuda_peak_reserved_bytes": 0,
        }
        return ModelResponse(
            text=text,
            input_tokens=120,
            output_tokens=1,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )


def preflight_bundle(root: Path, *, expected_digest: str = FROZEN_ARTIFACT_DIGEST) -> dict[str, Any]:
    bundle = load_bundle(root)
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("experiment_id", bundle.request_manifest.get("experiment_id") == EXPERIMENT_ID)
    check("request_cap", bundle.request_manifest.get("request_cap") == REQUEST_CAP)
    check("request_count_18", len(bundle.requests) == REQUEST_CAP, len(bundle.requests))
    check("visual_count_12", sum(request.kind == "visual" for request in bundle.requests) == VISUAL_COUNT)
    check("masked_count_6", sum(request.kind == "masked_control" for request in bundle.requests) == MASKED_COUNT)
    check("pair_count_6", len({request.pair_id for request in bundle.requests}) == PAIR_COUNT)
    check("request_order", tuple(request.request_id for request in bundle.requests) == EXECUTION_ORDER)
    check("unique_request_ids", len({request.request_id for request in bundle.requests}) == REQUEST_CAP)
    check("unique_cache_keys", len({request.cache_key for request in bundle.requests}) == REQUEST_CAP)
    check("unique_all_images", len({request.image_sha256 for request in bundle.requests}) == REQUEST_CAP)
    check("unique_visual_images", len({request.image_sha256 for request in bundle.requests if request.kind == "visual"}) == VISUAL_COUNT)
    check("image_dimensions", all(request.image.size == CANVAS_DIMENSIONS for request in bundle.requests))
    check("patch_aligned_dimensions", all(request.image.width % 28 == 0 and request.image.height % 28 == 0 for request in bundle.requests))
    check("six_contact_sheets", len(bundle.contact_sheet_bytes) == 6)
    check("frozen_digest", artifact_digest(bundle) == expected_digest, {"actual": artifact_digest(bundle), "expected": expected_digest})
    check("model_identity", bundle.config_manifest.get("model_id") == MODEL_ID and bundle.config_manifest.get("model_revision") == MODEL_REVISION)
    check("generation_frozen", bundle.config_manifest.get("generation") == GENERATION)
    check("parser_frozen", bundle.config_manifest.get("parser", {}).get("version") == PARSER_VERSION)
    check("canvas_frozen", bundle.config_manifest.get("canvas", {}).get("width") == CANVAS_DIMENSIONS[0] and bundle.config_manifest.get("canvas", {}).get("height") == CANVAS_DIMENSIONS[1])

    visual_by_context = {request.context_id: request for request in bundle.requests if request.kind == "visual"}
    pair_checks = []
    for pair_id in PAIR_IDS:
        reqs = [request for request in bundle.requests if request.pair_id == pair_id and request.kind == "visual"]
        mask = next(request for request in bundle.requests if request.pair_id == pair_id and request.kind == "masked_control")
        alpha = next(request for request in reqs if request.context_id.endswith("-alpha"))
        beta = next(request for request in reqs if request.context_id.endswith("-beta"))
        source = visual_by_context[str(mask.source_context_id)]
        pair_checks.append({
            "pair_id": pair_id,
            "two_visual_members": len(reqs) == 2,
            "prompt_identical": alpha.prompt_sha256 == beta.prompt_sha256 == mask.prompt_sha256,
            "public_identical": alpha.public_payload_sha256 == beta.public_payload_sha256 == mask.public_payload_sha256,
            "answers_differ": bundle.references[alpha.request_id].answer != bundle.references[beta.request_id].answer,
            "mask_source_present": source.context_id == mask.source_context_id,
            "mask_prompt_matches_source": mask.prompt_sha256 == source.prompt_sha256,
            "mask_public_matches_source": mask.public_payload_sha256 == source.public_payload_sha256,
            "mask_image_differs": mask.image_sha256 != source.image_sha256,
            "mask_reference_matches_source": bundle.references[mask.request_id].answer == bundle.references[source.request_id].answer,
        })
    check("pair_invariants", all(all(value for key, value in row.items() if key != "pair_id") for row in pair_checks), pair_checks)
    check("two_pairs_per_task", all(sum(1 for pair_id in PAIR_IDS if bundle.references[next(request.request_id for request in bundle.requests if request.pair_id == pair_id and request.kind == "visual")].task == task) == 2 for task in TASKS))

    forbidden = []
    for request in bundle.requests:
        reference = bundle.references[request.request_id]
        public_text = canonical_json(request.public_payload)
        if reference.answer.lower() in public_text.lower():
            forbidden.append({"request_id": request.request_id, "where": "public_payload", "answer": reference.answer})
        if reference.answer.lower() in request.image_path.lower() or reference.answer.lower() in request.request_id.lower() or reference.answer.lower() in request.context_id.lower():
            forbidden.append({"request_id": request.request_id, "where": "identifier", "answer": reference.answer})
        if "answer" in request.public_payload:
            forbidden.append({"request_id": request.request_id, "where": "answer_key", "answer": reference.answer})
    check("no_answer_in_public_or_identifiers", not forbidden, forbidden)
    check("zero_evaluator_leakage", not forbidden, forbidden)
    check("reference_separate", all("answer" not in row for row in bundle.request_manifest["requests"]))
    check("contact_sheets_human_only", all("HUMAN REVIEW" not in request.prompt for request in bundle.requests))

    synthetic = SyntheticBackend(bundle)
    dry_run = run_experiment(synthetic, bundle, Path("unused-atomic-preflight"), write=False)
    check("synthetic_visual_12_of_12", dry_run["visual"]["exact_count"] == 12, dry_run["visual"])
    check("synthetic_pairs_6_of_6", dry_run["both_correct_semantic_pairs"] == 6)
    check("synthetic_masks_not_correct", dry_run["masked"]["exact_count"] == 0)
    check("synthetic_positive_improvement", dry_run["paired_visual_minus_masked"] > 0)
    check("synthetic_all_18_attempted", dry_run["request_accounting"]["attempted"] == 18)

    report = {
        "schema_version": "atomic-preflight-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "CPU_READY_FOR_KAGGLE" if all(item["passed"] for item in checks) else "PREFLIGHT_FAILED",
        "checks": checks,
        "check_count": len(checks),
        "failed_checks": [item for item in checks if not item["passed"]],
        "artifact_digest": artifact_digest(bundle),
        "request_order": [request.request_id for request in bundle.requests],
        "synthetic_dry_run": {
            "visual_exact": dry_run["visual"]["exact_count"],
            "masked_exact": dry_run["masked"]["exact_count"],
            "pairs_both_correct": dry_run["both_correct_semantic_pairs"],
            "paired_visual_minus_masked": dry_run["paired_visual_minus_masked"],
            "attempted": dry_run["request_accounting"]["attempted"],
        },
    }
    return report
