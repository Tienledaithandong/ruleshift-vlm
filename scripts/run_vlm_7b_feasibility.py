"""Execute the frozen 7B capacity feasibility test; no automatic retry."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.agents.vlm_backend import ModelRequest
from ruleshift.agents.vlm_7b_backend import FrozenQwen7BBackend, Stub7BBackend
from ruleshift.evaluator import vlm_7b_feasibility as feasibility
from ruleshift.evaluator.vlm_smoke import assert_prompt_public
from ruleshift.evaluator.vlm_smoke_parser import parse_action

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = REPO_ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = REPO_ROOT / "docs" / "VLM_7B_CAPACITY_FEASIBILITY_PROTOCOL.md"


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


def _snapshot_override(manifest: dict) -> dict:
    override = os.environ.get("RULESHIFT_SNAPSHOT_PATH", "").strip()
    if not override:
        return manifest
    updated = dict(manifest)
    updated["snapshot_path"] = override
    updated["snapshot_path_source"] = "RULESHIFT_SNAPSHOT_PATH"
    return updated


def _request_record(item: feasibility.CapacityRequest, request: ModelRequest) -> dict[str, Any]:
    payload = dataclasses.asdict(request)
    payload.pop("image", None)
    return {
        "request_manifest": feasibility.manifest_record(item),
        "model_request": payload,
        "request_fingerprint": request.fingerprint(),
        "prompt": request.prompt,
    }


def _run_metadata(mode: str, backend: Any) -> dict[str, Any]:
    return {
        "experiment_id": feasibility.EXPERIMENT_ID,
        "mode": mode,
        "backend": getattr(backend, "backend_id", type(backend).__name__),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "cwd": str(Path.cwd()),
        "timestamp_utc": _now(),
        "request_cap": feasibility.REQUEST_CAP,
        "automatic_retries": 0,
        "image_inputs": False,
        "quantization": None,
    }


def _hardware_check() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"ok": False, "reason": "CUDA unavailable", "cuda_available": False}
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    capability = [int(props.major), int(props.minor)]
    ok = capability[0] >= 8 and int(total) >= feasibility.runtime_contract()["minimum_gpu_memory_bytes"] and int(free) >= feasibility.runtime_contract()["minimum_gpu_memory_bytes"]
    return {
        "ok": bool(ok),
        "cuda_available": True,
        "device_name": props.name,
        "capability": capability,
        "total_memory_bytes": int(total),
        "free_memory_bytes": int(free),
        "minimum_capability_major": 8,
        "minimum_memory_bytes": feasibility.runtime_contract()["minimum_gpu_memory_bytes"],
        "device_count": int(torch.cuda.device_count()),
    }


def _runtime_audit(backend: FrozenQwen7BBackend) -> dict[str, Any]:
    import torch

    props = torch.cuda.get_device_properties(0)
    parameter_dtypes = Counter(str(parameter.dtype) for parameter in backend._model.parameters())
    parameter_count = int(sum(parameter.numel() for parameter in backend._model.parameters()))
    capability = (int(props.major), int(props.minor))
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": props.name,
        "capability": list(capability),
        "total_memory_bytes": int(props.total_memory),
        "parameter_count": parameter_count,
        "parameter_dtypes": dict(parameter_dtypes),
        "model_parameter_dtype": str(next(backend._model.parameters()).dtype),
        "attention_implementation": getattr(backend._model.config, "_attn_implementation", None),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
        "bf16_supported_flag": bool(torch.cuda.is_bf16_supported()),
        "bf16_hardware_native": bool(capability[0] >= 8),
        "is_t4": "T4" in str(props.name),
        "precision_changed": False,
        "quantization": None,
        "offload": None,
        "load_metadata": dict(backend.load_metadata),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _make_backend(mode: str, backend: str, snapshot: Path | None) -> Any:
    if mode == "dry_run":
        if backend != "stub":
            raise ValueError("dry-run mode requires --backend stub")
        return Stub7BBackend()
    if backend != "qwen":
        raise ValueError("execute mode requires --backend qwen")
    if snapshot is None:
        raise ValueError("execute mode requires --snapshot")
    return FrozenQwen7BBackend(snapshot, device="cuda", dtype="bfloat16")


def _incomplete_arm(arm: str, n: int, note: str) -> dict[str, Any]:
    return {
        "arm": arm,
        "n": n,
        "complete": False,
        "eligible_for_capacity_followup": False,
        "eligibility_note": note,
        "details": [],
    }


def run(frozen: Path, out: Path, *, mode: str, backend_name: str, snapshot: Path | None, protocol: Path) -> dict[str, Any]:
    frozen = Path(frozen).resolve()
    out = Path(out).resolve()
    protocol = Path(protocol).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"refusing non-empty run output: {out}")
    freeze = feasibility.verify_freeze(frozen, source_paths_=feasibility.source_paths(protocol))
    plan = feasibility.build_plan()
    frozen_manifest = json.loads((frozen / "request_manifest.json").read_text(encoding="utf-8"))
    if [feasibility.manifest_record(item) for item in plan.requests] != frozen_manifest:
        raise ValueError("rebuilt manifest differs from the frozen manifest")
    checkpoint = _snapshot_override(json.loads((frozen / "checkpoint_manifest.json").read_text(encoding="utf-8")))
    backend = _make_backend(mode, backend_name, snapshot)
    if isinstance(backend, Stub7BBackend):
        backend.register_controls({item.prompt: str(item.control_action) for item in plan.controls})
    _write_json(out / "run_metadata.json", _run_metadata(mode, backend))
    runtime: dict[str, Any] = {
        "started_utc": _now(),
        "freeze_sha256": (frozen / "freeze.sha256").read_text(encoding="utf-8").strip(),
        "protocol_sha256": freeze["protocol_sha256"],
        "checkpoint_aggregate_sha256": checkpoint.get("aggregate_sha256"),
        "checkpoint_snapshot_path": checkpoint.get("snapshot_path"),
    }
    if mode == "execute":
        hardware = _hardware_check()
        runtime["hardware"] = hardware
        if not hardware["ok"]:
            runtime["audit"] = {"load_error": "hardware check failed", "hardware": hardware}
            _write_json(out / "runtime_audit.json", runtime)
            accounting = {
                "planned": feasibility.REQUEST_CAP,
                "attempted": 0,
                "completed": 0,
                "failed": 0,
                "model_calls": 0,
                "parsed": 0,
                "automatic_retries": 0,
                "elapsed_seconds": 0.0,
                "stopped": {"reason": "hardware_unsupported", "hardware": hardware},
            }
            _write_json(out / "request_accounting.json", accounting)
            summary = {
                "experiment_id": feasibility.EXPERIMENT_ID,
                "mode": mode,
                "backend": backend.backend_id,
                "request_accounting": accounting,
                "model_calls": 0,
                "attempted": 0,
                "completed": 0,
                "all_arms_complete": False,
                "synthetic_stub": False,
                "technical_stop": accounting["stopped"],
                "control_gate": {"n": 0, "passed_count": 0, "all_passed": False, "rows": []},
                "arms": {arm: _incomplete_arm(arm, 0, "hardware_unsupported") for arm in feasibility.CAPACITY_ARMS},
                "overall_capacity_pass": False,
                "runtime": runtime,
            }
            _write_json(out / "summary.json", summary)
            print(json.dumps(summary, indent=2, default=str))
            return summary
        feasibility.verify_checkpoint_manifest(checkpoint, hash_files=True)
        try:
            backend.load()
        except Exception as exc:
            runtime["audit"] = {"load_error": f"{type(exc).__name__}: {exc}"}
            _write_json(out / "runtime_audit.json", runtime)
            accounting = {"planned": feasibility.REQUEST_CAP, "attempted": 0, "completed": 0, "failed": 0, "model_calls": 0, "parsed": 0, "automatic_retries": 0, "elapsed_seconds": 0.0, "stopped": {"reason": "model_load_failed", "error": runtime["audit"]["load_error"]}}
            _write_json(out / "request_accounting.json", accounting)
            summary = {
                "experiment_id": feasibility.EXPERIMENT_ID,
                "mode": mode,
                "backend": backend.backend_id,
                "request_accounting": accounting,
                "model_calls": 0,
                "attempted": 0,
                "completed": 0,
                "all_arms_complete": False,
                "synthetic_stub": False,
                "technical_stop": accounting["stopped"],
                "control_gate": {"n": 0, "passed_count": 0, "all_passed": False, "rows": []},
                "arms": {arm: _incomplete_arm(arm, 0, "model_load_failed") for arm in feasibility.CAPACITY_ARMS},
                "overall_capacity_pass": False,
                "runtime": runtime,
            }
            _write_json(out / "summary.json", summary)
            print(json.dumps(summary, indent=2, default=str))
            return summary
        runtime["audit"] = _runtime_audit(backend)
    else:
        runtime["audit"] = {"synthetic_stub": True, "device": "cpu"}
    _write_json(out / "runtime_audit.json", runtime)

    responses: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None
    controls_checked = False
    control_gate: dict[str, Any] = {"n": 0, "passed_count": 0, "all_passed": False, "rows": []}
    started = time.perf_counter()
    for item in plan.requests:
        if len(responses) >= feasibility.REQUEST_CAP:
            stopped = {"reason": "request_budget_exceeded", "request_id": item.request_id}
            break
        if item.input_mode != "text":
            stopped = {"reason": "non_text_input", "request_id": item.request_id}
            break
        assert_prompt_public(item.prompt)
        frozen_row = frozen_manifest[item.request_index - 1]
        if frozen_row["request_id"] != item.request_id or frozen_row["prompt_sha256"] != feasibility.sha256_text(item.prompt):
            stopped = {"reason": "frozen_prompt_mismatch", "request_id": item.request_id}
            break
        request = dataclasses.replace(feasibility.make_model_request(item), backend_id=backend.backend_id)
        _append_jsonl(out / "requests.jsonl", _request_record(item, request))
        request_started = time.perf_counter()
        try:
            response = backend.generate(request)
            metadata = dict(getattr(backend, "last_metadata", {}))
            if metadata.get("image_seen"):
                raise RuntimeError("unexpected image tensor in a text-only request")
            if int(response.input_tokens) <= 0:
                raise RuntimeError("invalid input-token accounting")
            row = {
                "request_id": item.request_id,
                "phase": item.phase,
                "arm": item.arm,
                "status": "ok",
                "text": response.text,
                "input_tokens": int(response.input_tokens),
                "output_tokens": int(response.output_tokens),
                "latency_ms": float(response.latency_ms),
                "backend_id": response.backend_id,
                "metadata": metadata,
                "error": None,
            }
            parsed = parse_action(response.text, item.context.feasible_actions())
            parsed_rows.append({
                "request_id": item.request_id,
                "phase": item.phase,
                "arm": item.arm,
                "context_id": item.context_id,
                "selected_action": parsed.selected_action,
                "valid": bool(parsed.valid),
                "fallback": bool(parsed.fallback),
                "errors": list(parsed.errors),
                "raw_text": response.text,
            })
        except Exception as exc:
            row = {
                "request_id": item.request_id,
                "phase": item.phase,
                "arm": item.arm,
                "status": "error",
                "text": None,
                "input_tokens": None,
                "output_tokens": None,
                "latency_ms": (time.perf_counter() - request_started) * 1000,
                "backend_id": backend.backend_id,
                "metadata": dict(getattr(backend, "last_metadata", {})),
                "error": f"{type(exc).__name__}: {exc}",
            }
            stopped = {"reason": "request_error", "request_id": item.request_id, "error": row["error"]}
        responses.append(row)
        _append_jsonl(out / "responses.jsonl", row)
        if stopped is not None:
            break
        if item.phase == "positive_control" and len([r for r in responses if r["phase"] == "positive_control"]) == feasibility.CONTROL_COUNT:
            controls_checked = True
            control_gate = feasibility.control_outcomes(parsed_rows, plan)
            if not control_gate["all_passed"]:
                stopped = {"reason": "positive_control_failure", "request_id": item.request_id, "control_gate": control_gate}
                break
    elapsed = time.perf_counter() - started
    if not controls_checked:
        control_gate = feasibility.control_outcomes(parsed_rows, plan)

    ok_responses = [row for row in responses if row["status"] == "ok"]
    accounting = {
        "planned": feasibility.REQUEST_CAP,
        "attempted": len(responses),
        "completed": len(ok_responses),
        "failed": len(responses) - len(ok_responses),
        "model_calls": len(responses),
        "parsed": len(parsed_rows),
        "automatic_retries": 0,
        "elapsed_seconds": elapsed,
        "stopped": stopped,
    }
    _write_json(out / "request_accounting.json", accounting)
    _write_jsonl(out / "parsed.jsonl", parsed_rows)
    _write_json(out / "parsed_actions.json", {"rows": parsed_rows})
    baselines = feasibility.baseline_diagnostics(plan)
    arms: dict[str, Any] = {}
    for arm in feasibility.CAPACITY_ARMS:
        arm_rows = [row for row in parsed_rows if row["arm"] == arm]
        if len(arm_rows) == 12 and len([row for row in responses if row.get("arm") == arm and row["status"] == "ok"]) == 12 and stopped is None:
            arms[arm] = feasibility.score_capacity_arm(arm_rows, plan, arm, baselines=baselines)
            arms[arm]["complete"] = True
        else:
            arms[arm] = _incomplete_arm(arm, len(arm_rows), "incomplete_capacity_arm")
    all_arms_complete = all(arms[arm].get("complete", False) for arm in feasibility.CAPACITY_ARMS)
    technical_reasons = {"request_error", "request_budget_exceeded", "non_text_input", "frozen_prompt_mismatch"}
    technical_stop = stopped if stopped is not None and stopped.get("reason") in technical_reasons else None
    primary_eligible = bool(arms.get("C2", {}).get("eligible_for_capacity_followup", False))
    overall = bool(control_gate["all_passed"] and primary_eligible and not (mode == "dry_run"))
    if mode == "dry_run":
        for arm in feasibility.CAPACITY_ARMS:
            arms[arm]["eligible_for_capacity_followup"] = False
            arms[arm]["eligibility_note"] = "synthetic stub dry run; not scientific"
    summary = {
        "experiment_id": feasibility.EXPERIMENT_ID,
        "mode": mode,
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
        "overall_capacity_pass": overall,
        "primary_capacity_arm": "C2",
        "runtime": runtime,
        "frozen_hashes": {key: freeze[key] for key in sorted(freeze) if key.endswith("_sha256")},
    }
    _write_json(out / "summary.json", summary)
    _write_json(out / "aggregate.json", {
        "experiment_id": feasibility.EXPERIMENT_ID,
        "mode": mode,
        "request_accounting": accounting,
        "control_gate": control_gate,
        "arm_eligibility": {arm: arms[arm].get("eligible_for_capacity_followup", False) for arm in feasibility.CAPACITY_ARMS},
        "eligible_arms": [arm for arm in feasibility.CAPACITY_ARMS if arms[arm].get("eligible_for_capacity_followup", False)],
        "overall_capacity_pass": overall,
        "technical_stop": technical_stop,
        "stopped": stopped,
        "synthetic_stub": mode == "dry_run",
    })
    print(json.dumps({
        "mode": mode,
        "attempted": len(responses),
        "completed": len(ok_responses),
        "control_gate": control_gate,
        "stop": stopped,
        "eligible_arms": [arm for arm in feasibility.CAPACITY_ARMS if arms[arm].get("eligible_for_capacity_followup", False)],
        "overall_capacity_pass": overall,
    }, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("dry_run", "execute"), required=True)
    parser.add_argument("--backend", choices=("stub", "qwen"), default="qwen")
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    try:
        summary = run(
            args.frozen.resolve(),
            args.out.resolve(),
            mode=args.mode,
            backend_name=args.backend,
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
