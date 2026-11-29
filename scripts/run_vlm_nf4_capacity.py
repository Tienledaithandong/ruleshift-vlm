"""Execute one frozen NF4 model block (30 requests) with no automatic retry."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.agents.vlm_backend import ModelRequest
from ruleshift.agents.vlm_nf4_backend import FrozenQwenNF4Backend, StubNF4Backend
from ruleshift.evaluator import vlm_nf4_capacity as nf4
from ruleshift.evaluator.vlm_smoke import assert_prompt_public
from ruleshift.evaluator.vlm_smoke_parser import parse_action

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = REPO_ROOT / "results" / "vlm_nf4_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = REPO_ROOT / "docs" / "VLM_NF4_CAPACITY_PROTOCOL.md"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, default=str) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")
        handle.flush()


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def _snapshot_override(manifest: dict, model_key: str) -> dict:
    names = [f"RULESHIFT_{model_key.upper()}_SNAPSHOT_PATH"]
    if model_key == "7b":
        names.append("RULESHIFT_SNAPSHOT_PATH")
    selected = ""
    for name in names:
        selected = os.environ.get(name, "").strip()
        if selected:
            break
    if not selected:
        return manifest
    updated = dict(manifest)
    updated["snapshot_path"] = selected
    updated["snapshot_path_source"] = name
    return updated


def _host_memory() -> dict[str, int]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"total_bytes": int(vm.total), "available_bytes": int(vm.available)}
    except Exception:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, raw = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(raw.strip().split()[0]) * 1024
        return {
            "total_bytes": values.get("MemTotal", 0),
            "available_bytes": values.get("MemAvailable", 0),
        }


def _hardware_check(model_key: str) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
        "host_memory": _host_memory(),
        "working_disk": shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").exists() else REPO_ROOT),
    }
    gate = nf4.MEMORY_GATES[model_key]
    reasons: list[str] = []
    if not result["cuda_available"]:
        reasons.append("CUDA unavailable")
    if result["device_count"] != 1:
        reasons.append(f"expected one CUDA device, got {result['device_count']}")
    if result["cuda_available"] and result["device_count"] == 1:
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        result.update({
            "device_name": props.name,
            "capability": [int(props.major), int(props.minor)],
            "total_memory_bytes": int(total),
            "free_memory_bytes": int(free),
            "fp16_supported": bool(int(props.major) >= 7),
        })
        if int(props.major) < 7:
            reasons.append(f"compute capability {props.major}.{props.minor} below 7.0")
        if "T4" not in str(props.name):
            reasons.append(f"authorized device is T4, got {props.name!r}")
        if int(total) < gate["minimum_total_gpu_bytes"]:
            reasons.append(f"GPU total {total} below {gate['minimum_total_gpu_bytes']}")
        if int(free) < gate["minimum_free_gpu_bytes"]:
            reasons.append(f"GPU free {free} below {gate['minimum_free_gpu_bytes']}")
    host = result["host_memory"]
    if host["total_bytes"] < gate["minimum_host_ram_bytes"]:
        reasons.append(f"host RAM {host['total_bytes']} below gate")
    if host["available_bytes"] < gate["minimum_host_available_bytes"]:
        reasons.append(f"host available RAM {host['available_bytes']} below gate")
    disk_free = int(result["working_disk"].free)
    result["working_disk"] = {"total_bytes": int(result["working_disk"].total), "free_bytes": disk_free}
    if disk_free < gate["minimum_working_disk_bytes"]:
        reasons.append(f"working disk {disk_free} below gate")
    result["gate"] = gate
    result["ok"] = not reasons
    result["reasons"] = reasons
    return result


def _dependency_check() -> dict[str, Any]:
    import accelerate
    import bitsandbytes
    import torch
    import transformers

    observed = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": str(torch.version.cuda),
        "transformers": transformers.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "accelerate": accelerate.__version__,
    }
    expected = nf4.DEPENDENCY_LOCK
    reasons = []
    if not observed["python"].startswith(expected["python"] + "."):
        reasons.append(f"python {observed['python']} != {expected['python']}")
    if observed["torch"] != expected["torch"]:
        reasons.append(f"torch {observed['torch']} != {expected['torch']}")
    if observed["torch_cuda"] != expected["torch_cuda"]:
        reasons.append(f"CUDA {observed['torch_cuda']} != {expected['torch_cuda']}")
    for key in ("transformers", "bitsandbytes", "accelerate"):
        if observed[key] != expected[key]:
            reasons.append(f"{key} {observed[key]} != {expected[key]}")
    try:
        from bitsandbytes.nn import Linear4bit  # noqa: F401
    except Exception as exc:
        reasons.append(f"bitsandbytes Linear4bit import failed: {type(exc).__name__}: {exc}")
    if not torch.cuda.is_available():
        reasons.append("CUDA unavailable for bitsandbytes")
    return {"ok": not reasons, "observed": observed, "expected": expected, "reasons": reasons}


def _runtime_audit(backend: FrozenQwenNF4Backend) -> dict[str, Any]:
    import torch

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device_name": props.name,
        "capability": [int(props.major), int(props.minor)],
        "total_memory_bytes": int(total),
        "free_memory_bytes_after_load": int(free),
        "load_metadata": dict(backend.load_metadata),
        "quantization_audit": dict(backend.quantization_audit),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "model_count_resident": 1,
        "both_models_resident": False,
        "quantization": nf4.quantization_payload(),
        "dependencies": nf4.dependency_payload(),
    }


def _make_backend(mode: str, model_key: str, snapshot: Path | None) -> Any:
    if mode == "dry_run":
        return StubNF4Backend(model_key)
    if snapshot is None:
        raise ValueError("execute mode requires --snapshot")
    return FrozenQwenNF4Backend(model_key, snapshot)


def _incomplete_arm(arm: str, note: str, n: int = 0) -> dict[str, Any]:
    return {
        "arm": arm,
        "model_key": nf4.ARM_MODEL[arm],
        "n": n,
        "complete": False,
        "eligible_for_capacity_followup": False,
        "eligibility_note": note,
        "details": [],
    }


def _selected_requests(plan: nf4.NF4Plan, model_arg: str, mode: str) -> tuple[nf4.NF4Request, ...]:
    if model_arg == "all":
        if mode != "dry_run":
            raise ValueError("execute mode requires exactly one model")
        return plan.requests
    return plan.model_requests(model_arg)


def _request_record(item: nf4.NF4Request, request: ModelRequest) -> dict[str, Any]:
    payload = dataclasses.asdict(request)
    payload.pop("image", None)
    return {
        "request_manifest": nf4.manifest_record(item),
        "model_request": payload,
        "request_fingerprint": request.fingerprint(),
        "cache_key": nf4.cache_key(item),
        "prompt": request.prompt,
    }


def _write_load_failure(out: Path, mode: str, backend: Any, plan: nf4.NF4Plan, model_arg: str, runtime: dict[str, Any], reason: str, error: str) -> dict[str, Any]:
    arms = list(nf4.ARMS_BY_MODEL.get(model_arg, ("Q1", "Q2", "Q3", "Q4")))
    accounting = {
        "planned": len(_selected_requests(plan, model_arg, mode)),
        "attempted": 0,
        "completed": 0,
        "failed": 0,
        "model_calls": 0,
        "parsed": 0,
        "automatic_retries": 0,
        "elapsed_seconds": 0.0,
        "stopped": {"reason": reason, "error": error, "model_key": model_arg},
    }
    _write_json(out / "request_accounting.json", accounting)
    summary = {
        "experiment_id": nf4.EXPERIMENT_ID,
        "mode": mode,
        "model_key": model_arg,
        "backend": getattr(backend, "backend_id", type(backend).__name__),
        "request_accounting": accounting,
        "model_calls": 0,
        "all_arms_complete": False,
        "synthetic_stub": mode == "dry_run",
        "technical_stop": accounting["stopped"],
        "stopped": accounting["stopped"],
        "control_gate": {"n": 0, "passed_count": 0, "all_passed": False, "rows": []},
        "arms": {arm: _incomplete_arm(arm, reason) for arm in arms},
        "overall_capacity_pass": False,
        "model_capacity_pass": False,
        "runtime": runtime,
    }
    _write_json(out / "summary.json", summary)
    _write_json(out / "aggregate.json", {
        "experiment_id": nf4.EXPERIMENT_ID,
        "mode": mode,
        "model_key": model_arg,
        "request_accounting": accounting,
        "overall_capacity_pass": False,
        "model_capacity_pass": False,
        "technical_stop": accounting["stopped"],
    })
    print(json.dumps(summary, indent=2, default=str))
    return summary


def run(
    frozen: Path,
    out: Path,
    *,
    mode: str,
    model_arg: str,
    snapshot: Path | None,
    protocol: Path,
) -> dict[str, Any]:
    frozen = Path(frozen).resolve()
    out = Path(out).resolve()
    protocol = Path(protocol).resolve()
    if model_arg not in (*nf4.MODEL_KEYS, "all"):
        raise ValueError(f"unknown model: {model_arg}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"refusing non-empty run output: {out}")
    freeze = nf4.verify_freeze(frozen, source_paths_=nf4.source_paths(protocol))
    plan = nf4.build_plan()
    selected = _selected_requests(plan, model_arg, mode)
    if len(selected) > (nf4.TOTAL_REQUEST_CAP if mode == "dry_run" else nf4.PER_MODEL_REQUEST_CAP):
        raise ValueError("selected request count exceeds the authorized cap")
    frozen_manifest = json.loads((frozen / "request_manifest.json").read_text(encoding="utf-8"))
    if [nf4.manifest_record(item) for item in plan.requests] != frozen_manifest:
        raise ValueError("rebuilt manifest differs from the frozen manifest")
    runtime: dict[str, Any] = {
        "started_utc": _now(),
        "freeze_sha256": (frozen / "freeze.sha256").read_text(encoding="utf-8").strip(),
        "protocol_sha256": freeze["protocol_sha256"],
        "model_key": model_arg,
        "request_cap": nf4.TOTAL_REQUEST_CAP,
        "per_model_request_cap": nf4.PER_MODEL_REQUEST_CAP,
        "cache_namespace": nf4.sha256_json({
            "experiment_id": nf4.EXPERIMENT_ID,
            "model_key": model_arg,
            "quantization": nf4.quantization_payload(),
        }),
        "historical_bf16_reuse": False,
    }
    checkpoint_manifests = {}
    for key in ({model_arg} if model_arg != "all" else set(nf4.MODEL_KEYS)):
        raw = json.loads((frozen / f"checkpoint_manifest_{key}.json").read_text(encoding="utf-8"))
        checkpoint_manifests[key] = _snapshot_override(raw, key)
    runtime["checkpoint_manifests"] = {key: {"aggregate_sha256": value.get("aggregate_sha256"), "snapshot_path": value.get("snapshot_path")} for key, value in checkpoint_manifests.items()}

    backend = _make_backend(mode, model_arg if model_arg != "all" else "3b", snapshot)
    if isinstance(backend, StubNF4Backend):
        backend.register_controls({
            item.prompt: str(item.control_action)
            for item in selected
            if item.phase == "positive_control"
        })
    _write_json(out / "run_metadata.json", {
        "experiment_id": nf4.EXPERIMENT_ID,
        "mode": mode,
        "model_key": model_arg,
        "backend": getattr(backend, "backend_id", type(backend).__name__),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "cwd": str(Path.cwd()),
        "timestamp_utc": _now(),
        "request_cap": nf4.TOTAL_REQUEST_CAP,
        "automatic_retries": 0,
        "image_inputs": False,
        "quantization": nf4.quantization_payload(),
        "dependencies": nf4.dependency_payload(),
    })

    if mode == "execute":
        dependencies = _dependency_check()
        runtime["dependencies"] = dependencies
        if not dependencies["ok"]:
            runtime["audit"] = {"hardware_or_dependency_error": "dependency gate failed", "dependencies": dependencies}
            _write_json(out / "runtime_audit.json", runtime)
            return _write_load_failure(out, mode, backend, plan, model_arg, runtime, "dependency_unsupported", "; ".join(dependencies["reasons"]))
        hardware = _hardware_check(model_arg)
        runtime["hardware"] = hardware
        if not hardware["ok"]:
            runtime["audit"] = {"hardware_or_dependency_error": "hardware gate failed", "hardware": hardware}
            _write_json(out / "runtime_audit.json", runtime)
            return _write_load_failure(out, mode, backend, plan, model_arg, runtime, "hardware_unsupported", "; ".join(hardware["reasons"]))
        nf4.verify_checkpoint_manifest(checkpoint_manifests[model_arg], hash_files=True)
        try:
            backend.load()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            runtime["audit"] = {"load_error": error}
            _write_json(out / "runtime_audit.json", runtime)
            return _write_load_failure(out, mode, backend, plan, model_arg, runtime, "model_load_failed", error)
        runtime["audit"] = _runtime_audit(backend)
        _write_json(out / "quantization_audit.json", backend.quantization_audit)
    else:
        runtime["audit"] = {"synthetic_stub": True, "device": "cpu", "quantization": nf4.quantization_payload()}
    _write_json(out / "runtime_audit.json", runtime)

    responses: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None
    control_gate: dict[str, Any] = {"n": 0, "passed_count": 0, "all_passed": False, "rows": []}
    controls_done: set[str] = set()
    started = time.perf_counter()
    for item in selected:
        if len(responses) >= len(selected):
            stopped = {"reason": "request_budget_exceeded", "request_id": item.request_id}
            break
        if item.input_mode != "text":
            stopped = {"reason": "non_text_input", "request_id": item.request_id}
            break
        assert_prompt_public(item.prompt)
        frozen_row = frozen_manifest[item.global_index - 1]
        if frozen_row["request_id"] != item.request_id or frozen_row["prompt_sha256"] != nf4.sha256_text(item.prompt):
            stopped = {"reason": "frozen_prompt_mismatch", "request_id": item.request_id}
            break
        request = dataclasses.replace(nf4.make_model_request(item), backend_id=backend.backend_id)
        _append_jsonl(out / "requests.jsonl", _request_record(item, request))
        request_started = time.perf_counter()
        try:
            response = backend.generate(request)
            metadata = dict(getattr(backend, "last_metadata", {}))
            if metadata.get("image_seen"):
                raise RuntimeError("unexpected image tensor in a text-only request")
            if int(response.input_tokens) <= 0:
                raise RuntimeError("invalid input-token accounting")
            if int(response.output_tokens) < 0 or int(response.output_tokens) > nf4.MAX_NEW_TOKENS:
                raise RuntimeError("output token count outside generation budget")
            row = {
                "request_id": item.request_id,
                "model_key": item.model_key,
                "phase": item.phase,
                "arm": item.arm,
                "status": "ok",
                "text": response.text,
                "input_tokens": int(response.input_tokens),
                "output_tokens": int(response.output_tokens),
                "latency_ms": float(response.latency_ms),
                "backend_id": response.backend_id,
                "metadata": metadata,
                "cache_key": nf4.cache_key(item),
                "error": None,
            }
            parsed = parse_action(response.text, item.feasible_actions())
            parsed_rows.append({
                "request_id": item.request_id,
                "model_key": item.model_key,
                "phase": item.phase,
                "arm": item.arm,
                "context_id": item.context_id,
                "selected_action": parsed.selected_action,
                "valid": bool(parsed.valid),
                "fallback": bool(parsed.fallback),
                "errors": list(parsed.errors),
                "raw_text": response.text,
                "input_tokens": int(response.input_tokens),
                "output_tokens": int(response.output_tokens),
                "latency_ms": float(response.latency_ms),
                "gpu_time_s": metadata.get("gpu_time_s"),
                "synthetic_stub": bool(metadata.get("synthetic_stub")),
            })
        except Exception as exc:
            row = {
                "request_id": item.request_id,
                "model_key": item.model_key,
                "phase": item.phase,
                "arm": item.arm,
                "status": "error",
                "text": None,
                "input_tokens": None,
                "output_tokens": None,
                "latency_ms": (time.perf_counter() - request_started) * 1000,
                "backend_id": backend.backend_id,
                "metadata": dict(getattr(backend, "last_metadata", {})),
                "cache_key": nf4.cache_key(item),
                "error": f"{type(exc).__name__}: {exc}",
            }
            stopped = {"reason": "request_error", "request_id": item.request_id, "error": row["error"]}
        responses.append(row)
        _append_jsonl(out / "responses.jsonl", row)
        if stopped is not None:
            break
        if item.phase == "positive_control":
            model_controls = [row for row in responses if row["phase"] == "positive_control" and row["model_key"] == item.model_key]
            if len(model_controls) == nf4.CONTROL_COUNT:
                controls_done.add(item.model_key)
                gate = nf4.control_outcomes(parsed_rows, plan, item.model_key)
                if item.model_key == model_arg:
                    control_gate = gate
                if not gate["all_passed"]:
                    stopped = {"reason": "positive_control_failure", "model_key": item.model_key, "control_gate": gate}
                    break
    elapsed = time.perf_counter() - started
    if model_arg == "all":
        gates = [nf4.control_outcomes(parsed_rows, plan, key) for key in nf4.MODEL_KEYS]
        control_gate = {
            "n": sum(gate["n"] for gate in gates),
            "passed_count": sum(gate["passed_count"] for gate in gates),
            "all_passed": all(gate["all_passed"] for gate in gates),
            "rows": [row for gate in gates for row in gate["rows"]],
            "per_model": {gate["model_key"]: gate for gate in gates},
            "enters_benchmark_accuracy": False,
        }
    elif model_arg not in controls_done:
        control_gate = nf4.control_outcomes(parsed_rows, plan, model_arg)

    ok_responses = [row for row in responses if row["status"] == "ok"]
    accounting = {
        "planned": len(selected),
        "attempted": len(responses),
        "completed": len(ok_responses),
        "failed": len(responses) - len(ok_responses),
        "model_calls": len(responses),
        "parsed": len(parsed_rows),
        "automatic_retries": 0,
        "elapsed_seconds": elapsed,
        "stopped": stopped,
        "cache_namespace": runtime["cache_namespace"],
        "historical_bf16_reuse": False,
    }
    _write_json(out / "request_accounting.json", accounting)
    _write_jsonl(out / "parsed.jsonl", parsed_rows)
    _write_json(out / "parsed_actions.json", {"rows": parsed_rows})
    baselines = nf4.baseline_diagnostics(plan)
    arms: dict[str, Any] = {}
    model_keys = [model_arg] if model_arg in nf4.MODEL_KEYS else list(nf4.MODEL_KEYS)
    for key in model_keys:
        for arm in nf4.ARMS_BY_MODEL[key]:
            arm_rows = [row for row in parsed_rows if row["arm"] == arm]
            ok_arm = [row for row in responses if row.get("arm") == arm and row["status"] == "ok"]
            if len(arm_rows) == 12 and len(ok_arm) == 12:
                arms[arm] = nf4.score_arm(arm_rows, plan, arm, baselines=baselines)
                arms[arm]["complete"] = True
            else:
                arms[arm] = _incomplete_arm(arm, "incomplete_capacity_arm", len(arm_rows))
    all_arms_complete = bool(arms) and all(arm.get("complete", False) for arm in arms.values())
    technical_reasons = {"request_error", "request_budget_exceeded", "non_text_input", "frozen_prompt_mismatch"}
    technical_stop = stopped if stopped is not None and stopped.get("reason") in technical_reasons else None
    eligible_arms = [arm for arm, result in arms.items() if result.get("eligible_for_capacity_followup", False)]
    model_capacity_pass = bool(control_gate.get("all_passed") and eligible_arms and mode == "execute")
    if mode == "dry_run":
        for arm in arms:
            arms[arm]["eligible_for_capacity_followup"] = False
            arms[arm]["eligibility_note"] = "synthetic stub dry run; not scientific"
        model_capacity_pass = False

    per_request_latencies = [float(row["latency_ms"]) for row in ok_responses]
    computational = {
        "actual_gpu_identity": runtime.get("audit", {}).get("device_name"),
        "model_load_wall_time_s": runtime.get("audit", {}).get("load_metadata", {}).get("load_seconds"),
        "model_memory_footprint": {
            "allocated_bytes": runtime.get("audit", {}).get("load_metadata", {}).get("cuda_allocated_bytes"),
            "reserved_bytes": runtime.get("audit", {}).get("load_metadata", {}).get("cuda_reserved_bytes"),
            "free_after_load_bytes": runtime.get("audit", {}).get("load_metadata", {}).get("cuda_free_bytes"),
            "peak_allocated_bytes": runtime.get("audit", {}).get("cuda_peak_allocated_bytes"),
            "peak_reserved_bytes": runtime.get("audit", {}).get("cuda_peak_reserved_bytes"),
        },
        "input_tokens_total": sum(int(row["input_tokens"]) for row in ok_responses),
        "output_tokens_total": sum(int(row["output_tokens"]) for row in ok_responses),
        "per_request_latency_ms": per_request_latencies,
        "mean_latency_ms": (sum(per_request_latencies) / len(per_request_latencies)) if per_request_latencies else None,
        "max_latency_ms": max(per_request_latencies) if per_request_latencies else None,
        "total_generation_time_s": sum(float(row["metadata"].get("gpu_time_s") or 0) for row in ok_responses),
        "real_model_calls": len(responses),
        "quantized_module_count": runtime.get("audit", {}).get("quantization_audit", {}).get("quantized_module_count"),
        "parameter_dtypes": runtime.get("audit", {}).get("quantization_audit", {}).get("parameter_dtypes"),
        "nonquantized_parameter_dtypes": runtime.get("audit", {}).get("quantization_audit", {}).get("nonquantized_parameter_dtypes"),
    }
    summary = {
        "experiment_id": nf4.EXPERIMENT_ID,
        "mode": mode,
        "model_key": model_arg,
        "backend": backend.backend_id,
        "request_accounting": accounting,
        "model_calls": len(responses),
        "attempted": len(responses),
        "completed": len(ok_responses),
        "all_arms_complete": all_arms_complete,
        "synthetic_stub": mode == "dry_run",
        "technical_stop": technical_stop,
        "stopped": stopped,
        "control_gate": control_gate,
        "arms": arms,
        "baselines": baselines,
        "eligible_arms": eligible_arms,
        "model_capacity_pass": model_capacity_pass,
        "overall_capacity_pass": model_capacity_pass,
        "quantization": nf4.quantization_payload(),
        "computational": computational,
        "runtime": runtime,
        "frozen_hashes": {key: freeze[key] for key in sorted(freeze) if key.endswith("_sha256")},
    }
    _write_json(out / "summary.json", summary)
    _write_json(out / "aggregate.json", {
        "experiment_id": nf4.EXPERIMENT_ID,
        "mode": mode,
        "model_key": model_arg,
        "request_accounting": accounting,
        "control_gate": control_gate,
        "arm_eligibility": {arm: result.get("eligible_for_capacity_followup", False) for arm, result in arms.items()},
        "eligible_arms": eligible_arms,
        "model_capacity_pass": model_capacity_pass,
        "overall_capacity_pass": model_capacity_pass,
        "technical_stop": technical_stop,
        "stopped": stopped,
        "synthetic_stub": mode == "dry_run",
    })
    print(json.dumps({
        "mode": mode,
        "model": model_arg,
        "attempted": len(responses),
        "completed": len(ok_responses),
        "control_gate": control_gate,
        "stop": stopped,
        "eligible_arms": eligible_arms,
        "model_capacity_pass": model_capacity_pass,
    }, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("dry_run", "execute"), required=True)
    parser.add_argument("--model", choices=("3b", "7b", "all"), required=True)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    try:
        summary = run(
            args.frozen.resolve(),
            args.out.resolve(),
            mode=args.mode,
            model_arg=args.model,
            snapshot=args.snapshot.resolve() if args.snapshot else None,
            protocol=args.protocol.resolve(),
        )
        return 0 if summary["technical_stop"] is None else 1
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

