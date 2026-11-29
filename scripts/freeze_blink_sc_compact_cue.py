"""Freeze the executable 72-row manifest only after the technical gate passes.

The script preserves every proposed row byte-for-byte (including prompt/image/
payload hashes), records the measured single-T4 preflight, and keeps
authorized_scored_requests at zero. It does not launch a scientific request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_PROPOSED_SHA256 = "1ada1b4468e641454edb9cebeaf7a42fac621da53a8c207b2d1ca3a0176d1103"
EXPERIMENT_ID = "blink_sc_compact_cue_utility_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposed", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--packaging-failure", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proposed_path = args.proposed.resolve()
    preflight = args.preflight.resolve()
    packaging = args.packaging_failure.resolve()
    out = args.out.resolve()
    require(sha256_file(proposed_path) == EXPECTED_PROPOSED_SHA256, "proposed manifest changed")
    proposed = json.loads(proposed_path.read_text(encoding="utf-8"))
    require(proposed.get("request_cap") == 72 and len(proposed["requests"]) == 72, "not 72 rows")
    require(proposed.get("authorized_scored_requests") == 0, "proposed manifest authorizes scoring")

    summary = json.loads((preflight / "run_summary.json").read_text(encoding="utf-8"))
    kernel_summary = json.loads((preflight / "KAGGLE_SUMMARY.json").read_text(encoding="utf-8"))
    backend = json.loads((preflight / "backend_config.json").read_text(encoding="utf-8"))
    attempts = summary.get("attempts", [])
    failure = json.loads((packaging / "KAGGLE_SUMMARY.json").read_text(encoding="utf-8"))
    require(summary.get("status") == "FEASIBLE" and summary.get("technical_gate_passed") is True, "technical gate did not pass")
    require(summary.get("scored_requests") == 0 and summary.get("reference_answers_read") is False, "scored/evaluator contract violated")
    require(len(attempts) == 2 and all(item.get("status") == "SUCCESS" for item in attempts), "two successful attempts required")
    require(all(item.get("synthetic") is True and item.get("scored") is False for item in attempts), "attempts are not synthetic")
    require(all(item.get("input_tokens") == item.get("expected_total_tokens") for item in attempts), "worst-shape token mismatch")
    require(all(item.get("multimodal_ok") is True and item.get("complete_generation") is True for item in attempts), "incomplete generation")
    require(all(item.get("free_ok") is True and item.get("headroom_ok") is True for item in attempts), "headroom gate failed")
    require(failure.get("attempts_started") == 0 and failure.get("scored_requests") == 0, "packaging run made an attempt")
    require(backend.get("attention_implementation") == "sdpa", "attention implementation changed")
    require(backend.get("quantization", {}).get("single_gpu") is True and backend["quantization"].get("device_map") == {"": 0},
            "backend is not the frozen single-GPU configuration")
    require(backend.get("load_metadata", {}).get("revision") == "cc594898137f460bfe9f0759e9844b3ce807cfb5",
            "checkpoint revision changed")

    require(kernel_summary.get("status") == "FEASIBLE" and kernel_summary.get("technical_gate_passed") is True,
            "kernel technical gate did not pass")
    runner_seconds = float(summary["allocated_device_seconds"])
    kernel_seconds = float(kernel_summary["allocated_device_seconds"])
    failure_seconds = float(failure["allocated_device_seconds"])
    total_seconds = failure_seconds + kernel_seconds
    require(total_seconds <= 900.0, "combined GPU budget exceeded")
    frozen_at = datetime.now(timezone.utc).isoformat()
    manifest = dict(proposed)
    manifest.update({
        "schema_version": "blink-sc-compact-cue-executable-requests-v1",
        "executable": True,
        "execution_status": "FROZEN_AWAITING_SEPARATE_SCIENTIFIC_AUTHORIZATION",
        "authorized_scored_requests": 0,
        "frozen_at_utc": frozen_at,
        "proposed_manifest_sha256": EXPECTED_PROPOSED_SHA256,
        "technical_feasibility": {
            "status": "FEASIBLE",
            "single_gpu": True,
            "device": "Tesla T4",
            "attempts_started": len(attempts),
            "attempts_succeeded": sum(1 for item in attempts if item.get("status") == "SUCCESS"),
            "scored_requests": 0,
            "max_peak_allocated_bytes": max(item["memory_after"]["peak_allocated_bytes"] for item in attempts),
            "min_peak_headroom_bytes": min(item["peak_headroom_bytes"] for item in attempts),
            "min_free_after_bytes": min(item["memory_after"]["free_bytes"] for item in attempts),
            "preflight_kernel_device_seconds": kernel_seconds,
            "preflight_runner_device_seconds": runner_seconds,
            "packaging_failure_device_seconds": failure_seconds,
            "combined_device_seconds": total_seconds,
            "combined_device_hours": total_seconds / 3600.0,
            "budget_device_seconds": 900.0,
            "preflight_run_summary_sha256": sha256_file(preflight / "run_summary.json"),
            "preflight_backend_config_sha256": sha256_file(preflight / "backend_config.json"),
        },
    })
    out.mkdir(parents=True, exist_ok=True)
    final_path = out / "request_manifest.json"
    write_json(final_path, manifest)
    (out / "request_manifest.sha256").write_text(sha256_file(final_path) + "  request_manifest.json\n", encoding="utf-8")
    write_json(out / "backend_config.json", {
        "experiment_id": EXPERIMENT_ID,
        "backend_id": backend["backend_id"],
        "model_id": backend["model_id"],
        "revision": backend["revision"],
        "single_gpu": True,
        "visible_device_count": 1,
        "device_map": {"": 0},
        "attention_implementation": "sdpa",
        "quantization": backend["quantization"],
        "runtime": backend["runtime"],
        "load_metadata": backend["load_metadata"],
        "frozen_from": "preflight/backend_config.json",
        "no_attention_kernel_change": True,
        "no_offload": True,
    })
    write_json(out / "technical_gate.json", {
        "experiment_id": EXPERIMENT_ID,
        "status": "FEASIBLE",
        "technical_gate_passed": True,
        "scored_requests": 0,
        "reference_answers_read": False,
        "attempts_started": len(attempts),
        "attempts_succeeded": sum(1 for item in attempts if item.get("status") == "SUCCESS"),
        "attempts_failed": 0,
        "single_gpu": True,
        "device": "Tesla T4",
        "preflight_kernel_device_seconds": kernel_seconds,
        "preflight_runner_device_seconds": runner_seconds,
        "packaging_failure_device_seconds": failure_seconds,
        "combined_device_seconds": total_seconds,
        "combined_device_hours": total_seconds / 3600.0,
        "budget_device_seconds": 900.0,
        "within_gpu_budget": total_seconds <= 900.0,
        "worst_cases": [
            {"condition": item["condition"], "source_request_id": item["source_request_id"],
             "input_tokens": item["input_tokens"], "image_grid_thw": item["image_grid_thw"],
             "input_tokens_match_audit": item["input_tokens"] == item["expected_total_tokens"],
             "output_tokens": item["output_tokens"], "complete_generation": item["complete_generation"],
             "multimodal_ok": item["multimodal_ok"], "latency_ms": item["latency_ms"],
             "gpu_time_s": item["gpu_time_s"], "peak_allocated_bytes": item["memory_after"]["peak_allocated_bytes"],
             "peak_headroom_bytes": item["peak_headroom_bytes"], "free_after_bytes": item["memory_after"]["free_bytes"]}
            for item in attempts
        ],
        "packaging_failure": {
            "kernel_version": 1,
            "attempts_started": 0,
            "device_seconds": float(failure["allocated_device_seconds"]),
            "error": failure.get("error"),
        },
        "preflight": {
            "kernel_version": 2,
            "runner_device_seconds": runner_seconds,
            "kernel_device_seconds": kernel_seconds,
            "wall_seconds": float(summary["wall_seconds"]),
            "run_summary_sha256": sha256_file(preflight / "run_summary.json"),
            "attempts_sha256": sha256_file(preflight / "attempts.jsonl"),
            "attempt_results_sha256": sha256_file(preflight / "attempt_results.jsonl"),
        },
    })
    target = out / "preflight"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(preflight, target)
    target_failure = out / "packaging_failure_v1"
    if target_failure.exists():
        shutil.rmtree(target_failure)
    target_failure.mkdir(parents=True)
    for name in ("KAGGLE_SUMMARY.json",):
        shutil.copy2(packaging / name, target_failure / name)
    log_path = packaging / "ruleshift-blink-sc-compact-cue-preflight-v1.log"
    if log_path.is_file():
        shutil.copy2(log_path, target_failure / log_path.name)
    print(json.dumps({"manifest": str(final_path), "manifest_sha256": sha256_file(final_path),
                      "combined_device_seconds": total_seconds, "combined_device_hours": total_seconds / 3600.0},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
