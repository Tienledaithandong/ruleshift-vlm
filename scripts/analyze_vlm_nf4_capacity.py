"""Analyze completed NF4 runs; descriptive development evidence only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from ruleshift.evaluator import vlm_nf4_capacity as nf4

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PARSED = ROOT / "results" / "kaggle_belief_output_v3" / "results" / "vlm_prompt_belief_diagnostic" / "real" / "parsed.jsonl"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _input_manifest(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): nf4.file_sha256(path) for path in paths if path.is_file()}


def _load_model(root: Path, model_key: str) -> dict[str, Any]:
    directory = root / model_key
    flat = not directory.is_dir() and (root / "summary.json").is_file()
    errors = []
    result: dict[str, Any] = {"model_key": model_key, "directory": str(directory), "present": directory.is_dir() or flat, "flat_all": flat, "errors": errors}
    if not result["present"]:
        errors.append("model output directory missing")
        return result
    if flat:
        directory = root
    for name in ("summary.json", "request_accounting.json", "runtime_audit.json"):
        try:
            result[name] = _read_json(directory / name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    for name in ("parsed.jsonl", "requests.jsonl", "responses.jsonl"):
        try:
            result[name] = _read_jsonl(directory / name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    for name in ("quantization_audit.json", "aggregate.json"):
        path = directory / name
        if path.is_file():
            result[name] = _read_json(path)
    if flat:
        summary = dict(result["summary.json"])
        summary["arms"] = {arm: summary.get("arms", {}).get(arm) for arm in nf4.ARMS_BY_MODEL[model_key]}
        per_model = summary.get("control_gate", {}).get("per_model", {}).get(model_key)
        if per_model is not None:
            summary["control_gate"] = per_model
        result["summary.json"] = summary
        result["parsed.jsonl"] = [row for row in result.get("parsed.jsonl", []) if row.get("arm") in nf4.ARMS_BY_MODEL[model_key]]
        result["responses.jsonl"] = [row for row in result.get("responses.jsonl", []) if row.get("arm") in (*nf4.ARMS_BY_MODEL[model_key], nf4.CONTROL_ARM[model_key])]
        result["requests.jsonl"] = [row for row in result.get("requests.jsonl", []) if row.get("request_manifest", {}).get("model_key") == model_key]
    return result


def _model_gate(model: Mapping[str, Any]) -> dict[str, Any]:
    summary = model.get("summary.json", {})
    controls = summary.get("control_gate", {})
    arms = summary.get("arms", {})
    complete = all(bool(arm.get("complete", False)) for arm in arms.values()) if arms else False
    controls_ok = bool(controls.get("all_passed", False)) and len(controls.get("rows", [])) == nf4.CONTROL_COUNT
    eligible = [arm for arm, result in arms.items() if result.get("eligible_for_capacity_followup", False)]
    synthetic = bool(summary.get("synthetic_stub", False))
    return {
        "model_key": model["model_key"],
        "present": bool(model.get("present", False)),
        "controls_all_passed": controls_ok,
        "controls_passed_count": controls.get("passed_count"),
        "arms_present": sorted(arms),
        "all_arms_complete": complete,
        "eligible_arms": eligible,
        "synthetic_stub": synthetic,
        "technical_stop": summary.get("technical_stop"),
        "stopped": summary.get("stopped"),
        "model_capacity_pass": bool(controls_ok and complete and eligible and not synthetic),
    }


def _memory_record(model: Mapping[str, Any]) -> dict[str, Any]:
    runtime = model.get("runtime_audit.json", {})
    audit = runtime.get("audit", {}) if isinstance(runtime, dict) else {}
    load = audit.get("load_metadata", {}) if isinstance(audit, dict) else {}
    quantum = audit.get("quantization_audit", {}) if isinstance(audit, dict) else {}
    return {
        "model_key": model["model_key"],
        "device_name": audit.get("device_name"),
        "total_gpu_bytes": audit.get("total_memory_bytes"),
        "free_gpu_bytes_after_load": audit.get("free_memory_bytes_after_load"),
        "load_seconds": load.get("load_seconds"),
        "cuda_allocated_bytes": load.get("cuda_allocated_bytes"),
        "cuda_reserved_bytes": load.get("cuda_reserved_bytes"),
        "cuda_peak_allocated_bytes": audit.get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": audit.get("cuda_peak_reserved_bytes"),
        "quantized_module_count": quantum.get("quantized_module_count"),
        "parameter_dtypes": quantum.get("parameter_dtypes"),
        "nonquantized_parameter_dtypes": quantum.get("nonquantized_parameter_dtypes"),
        "note": "+".join(["quantized weights are NF4", "compute is FP16", "non-quantized floating parameters remain FP16"]),
    }


def _historical() -> list[dict[str, Any]]:
    if not HISTORICAL_PARSED.is_file():
        return []
    rows = _read_jsonl(HISTORICAL_PARSED)
    return [row for row in rows if row.get("arm") in ("B2", "B4")]


def _comparisons(plan: nf4.NF4Plan, models: Mapping[str, Any]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    old = _historical()
    pairs = [("Q3", "Q1"), ("Q4", "Q2"), ("Q2", "Q1"), ("Q4", "Q3")]
    for right_arm, left_arm in pairs:
        left = models.get(nf4.ARM_MODEL[left_arm], {}).get("summary.json", {}).get("arms", {}).get(left_arm)
        right = models.get(nf4.ARM_MODEL[right_arm], {}).get("summary.json", {}).get("arms", {}).get(right_arm)
        if not left or not right or not left.get("complete") or not right.get("complete"):
            comparisons[f"{right_arm}_vs_{left_arm}"] = {"available": False, "reason": "arm incomplete or missing"}
            continue
        left_rows = [row for row in models[nf4.ARM_MODEL[left_arm]].get("parsed.jsonl", []) if row.get("arm") == left_arm]
        right_rows = [row for row in models[nf4.ARM_MODEL[right_arm]].get("parsed.jsonl", []) if row.get("arm") == right_arm]
        comparison = nf4.paired_comparison(left_rows, right_rows, plan, left_arm, right_arm)
        comparison["available"] = True
        comparisons[f"{right_arm}_vs_{left_arm}"] = comparison
    historical_map = {"Q1_vs_B2": ("Q1", "B2"), "Q2_vs_B4": ("Q2", "B4")}
    for name, (new_arm, old_arm) in historical_map.items():
        summary = models.get(nf4.ARM_MODEL[new_arm], {}).get("summary.json", {}).get("arms", {}).get(new_arm)
        new_rows = [row for row in models.get(nf4.ARM_MODEL[new_arm], {}).get("parsed.jsonl", []) if row.get("arm") == new_arm]
        if not summary or not summary.get("complete") or len(new_rows) != 12 or not old:
            comparisons[name] = {"available": False, "reason": "new or historical arm incomplete"}
            continue
        try:
            comparator = nf4.historical_comparator_scores(plan, old, old_arm, new_arm)
        except Exception as exc:
            comparisons[name] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
            continue
        historical_summary = comparator["summary"]
        comparisons[name] = {
            "available": True,
            "new_arm": new_arm,
            "historical_arm": old_arm,
            "historical_summary": {key: historical_summary.get(key) for key in ("valid_count", "optimal_count", "optimal_action_accuracy_all", "mean_regret_all", "action_counts")},
            "new_summary": {key: summary.get(key) for key in ("valid_count", "optimal_count", "optimal_action_accuracy_all", "mean_regret_all", "action_counts")},
            "accuracy_delta_new_minus_historical": float(summary["optimal_action_accuracy_all"]) - float(historical_summary["optimal_action_accuracy_all"]),
            "mean_regret_delta_new_minus_historical": float(summary["mean_regret_all"]) - float(historical_summary["mean_regret_all"]),
            "confounds": ["quantization", "compute_precision", "runtime"],
            "interpretation": "secondary descriptive comparison; not an isolated quantization effect",
        }
    return comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.input.resolve()
    out = (args.out_dir or root / "analysis").resolve()
    out.mkdir(parents=True, exist_ok=True)
    models = {key: _load_model(root, key) for key in nf4.MODEL_KEYS}
    plan = nf4.build_plan()
    baselines = nf4.baseline_diagnostics(plan)
    gates = {key: _model_gate(model) for key, model in models.items()}
    passed = [key for key, gate in gates.items() if gate["model_capacity_pass"]]
    synthetic = any(gate["synthetic_stub"] for gate in gates.values())
    arms = {arm: models[nf4.ARM_MODEL[arm]].get("summary.json", {}).get("arms", {}).get(arm) for arm in nf4.ARM_MODEL}
    comparisons = _comparisons(plan, models)
    technical_stops = {key: gate["technical_stop"] for key, gate in gates.items() if gate["technical_stop"]}
    if synthetic:
        decision = "SYNTHETIC_ONLY_NOT_EVIDENCE"
        reason = "at least one block is a stub dry run"
    elif technical_stops:
        decision = "EXECUTION_INCOMPLETE"
        reason = "a technical stop occurred; preserve outputs and do not score missing requests"
    elif passed:
        decision = "VISUAL_FEASIBILITY_PROPOSAL_REQUIRED"
        reason = "at least one NF4 model passed the prespecified arm criteria; prepare a separate visual-feasibility proposal"
    elif all(gate["controls_all_passed"] for gate in gates.values()) and all(gate["all_arms_complete"] for gate in gates.values()):
        decision = "CLOSE_NF4_DIRECT_ACTION_APPROACH"
        reason = "both checkpoints completed controls but no arm met the prespecified capacity criteria"
    else:
        decision = "CLOSE_NF4_DIRECT_ACTION_APPROACH"
        reason = "no model passed; positive-control or arm failures are scientific outcomes for this design"
    analysis = {
        "experiment_id": nf4.EXPERIMENT_ID,
        "evidence_class": ("synthetic_stub_only" if synthetic else "real_nf4_execution"),
        "request_cap": nf4.TOTAL_REQUEST_CAP,
        "per_model_request_cap": nf4.PER_MODEL_REQUEST_CAP,
        "model_gates": gates,
        "arms": arms,
        "baselines": baselines,
        "comparisons": comparisons,
        "primary_descriptive_comparisons": ["Q3_vs_Q1", "Q4_vs_Q2"],
        "secondary_historical_comparisons": ["Q1_vs_B2", "Q2_vs_B4"],
        "confirmatory_p_values": False,
        "population_claims": False,
        "decision": decision,
        "decision_reason": reason,
        "passed_models": passed,
        "technical_stops": technical_stops,
        "memory": {key: _memory_record(model) for key, model in models.items()},
        "source_artifact_sha256": _input_manifest([
            root / key / name
            for key in nf4.MODEL_KEYS
            for name in ("summary.json", "request_accounting.json", "parsed.jsonl", "requests.jsonl", "responses.jsonl", "runtime_audit.json")
        ]),
    }
    nf4.write_json(out / "analysis.json", analysis)
    nf4.write_json(out / "arm_results.json", arms)
    nf4.write_json(out / "paired_comparisons.json", comparisons)
    nf4.write_json(out / "decision.json", {"decision": decision, "reason": reason, "passed_models": passed, "technical_stops": technical_stops, "confirmatory_p_values": False})
    nf4.write_json(out / "memory_report.json", analysis["memory"])
    nf4.write_json(out / "request_accounting.json", {key: models[key].get("request_accounting.json", {}) for key in nf4.MODEL_KEYS})
    nf4.write_json(out / "analysis_input_manifest.json", analysis["source_artifact_sha256"])
    print(json.dumps({"decision": decision, "reason": reason, "passed_models": passed, "out": str(out)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

