"""Bounded synthetic technical preflight for the compact-cue experiment.

The runner loads the frozen single-T4 NF4 backend, verifies the proposed
72-row manifest and CPU audit, and performs at most two non-scored synthetic
generations: worst retained R3, then worst retained R1. It never reads an
annotation, reference answer, or evaluator file, never retries, and records
every attempt before backend.generate().
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.agents.vlm_backend import ModelRequest  # noqa: E402
from ruleshift.agents.vlm_nf4_backend import FrozenQwenNF4Backend  # noqa: E402

EXPERIMENT_ID = "blink_sc_compact_cue_utility_v1"
CONDITIONS = ("R0", "R1", "R3")
LABELS = ("A", "B", "C", "D")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R3": 2}
REQUEST_CAP = 72
MAX_ATTEMPTS = 2
BUDGET_DEVICE_HOURS = 0.25
BUDGET_DEVICE_SECONDS = BUDGET_DEVICE_HOURS * 3600
MIN_FREE_AFTER_BYTES = 512 * 1024 ** 2
MIN_PEAK_HEADROOM_BYTES = 1 * 1024 ** 3
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def memory_stats(torch) -> dict:
    free, total = torch.cuda.mem_get_info(0)
    return {
        "device_index": 0,
        "device_name": torch.cuda.get_device_name(0),
        "allocated_bytes": int(torch.cuda.memory_allocated(0)),
        "reserved_bytes": int(torch.cuda.memory_reserved(0)),
        "free_bytes": int(free),
        "total_bytes": int(total),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
    }


def load_images(packet: Path, row: dict) -> list[np.ndarray]:
    images = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    require(len(images) == EXPECTED_IMAGES[row["condition"]], f"image count changed: {row['request_id']}")
    return images


def verify_row(packet: Path, row: dict) -> None:
    require(row["condition"] in CONDITIONS, "unexpected condition")
    require(row["executed"] is False, "row is already marked executed")
    require(row["request_id"] == f"{row['sample_id']}-{row['condition'].lower()}", "bad request id")
    require(row["max_new_tokens"] == 8, "generation setting changed")
    expected_payload = {key: value for key, value in row.items() if key != "payload_sha256"}
    require(hashlib.sha256(canonical_bytes(expected_payload)).hexdigest() == row["payload_sha256"],
            f"payload hash mismatch: {row['request_id']}")
    require(hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest() == row["prompt_sha256"],
            f"prompt hash mismatch: {row['request_id']}")
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        require(sha256_file(packet / relative) == digest, f"image hash mismatch: {relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    manifest_path = args.manifest.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    started = time.perf_counter()
    require(sha256_file(manifest_path) == args.manifest_sha256, "proposed manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    require(manifest.get("experiment_id") == EXPERIMENT_ID, "wrong experiment")
    require(manifest.get("request_cap") == REQUEST_CAP and len(manifest.get("requests", [])) == REQUEST_CAP,
            "manifest is not 72 rows")
    require(manifest.get("authorized_scored_requests") == 0, "proposed manifest authorizes scored requests")
    require(manifest.get("executable") is False, "proposed manifest must not be executable")
    require(audit.get("manifest_sha256") == args.manifest_sha256, "audit does not match manifest")
    require(audit.get("records") and len(audit["records"]) == REQUEST_CAP, "audit is not 72 rows")
    require(audit.get("reference_answers_read") is False and audit.get("generation_performed") is False,
            "audit contract violated")
    require(audit.get("single_gpu_audit_supported") is True, "CPU audit does not support single-GPU preflight")
    require(audit.get("max_estimated_peak_allocated_bytes", 0) + MIN_PEAK_HEADROOM_BYTES <= audit["model_memory_constants"]["t4_total_bytes"],
            "audited peak does not leave one GiB headroom")

    by_id = {row["request_id"]: row for row in manifest["requests"]}
    r3_id = audit["worst_cases"]["R3"]["request_id"]
    r1_id = audit["worst_cases"]["R1"]["request_id"]
    require(r3_id in by_id and r1_id in by_id, "worst-case rows missing from manifest")
    r3_row = by_id[r3_id]
    r1_row = by_id[r1_id]
    verify_row(packet, r3_row)
    verify_row(packet, r1_row)
    fixtures = [
        {"attempt_index": 1, "name": "synthetic-R3-worst", "condition": "R3",
         "source_request_id": r3_id, "row": r3_row,
         "expected_total_tokens": int(audit["worst_cases"]["R3"]["total_sequence_tokens"])},
        {"attempt_index": 2, "name": "synthetic-R1-worst", "condition": "R1",
         "source_request_id": r1_id, "row": r1_row,
         "expected_total_tokens": int(audit["worst_cases"]["R1"]["total_sequence_tokens"])},
    ]
    fixture_records = []
    for fixture in fixtures:
        row = fixture["row"]
        fixture_records.append({
            "attempt_index": fixture["attempt_index"],
            "name": fixture["name"],
            "synthetic": True,
            "scored": False,
            "reference_answer_read": False,
            "condition": fixture["condition"],
            "source_request_id": fixture["source_request_id"],
            "sample_id": row["sample_id"],
            "prompt_sha256": row["prompt_sha256"],
            "payload_sha256": row["payload_sha256"],
            "image_paths": row["image_paths"],
            "image_sha256s": row["image_sha256s"],
            "expected_total_tokens": fixture["expected_total_tokens"],
        })
    write_json(out / "fixtures.json", {"fixtures": fixture_records, "r3_worst": r3_id, "r1_worst": r1_id})

    import torch
    import transformers
    import accelerate
    import bitsandbytes

    require(torch.cuda.is_available(), "CUDA is not available")
    require(torch.cuda.device_count() == 1, f"single-GPU preflight requires exactly one visible GPU, got {torch.cuda.device_count()}")
    props = torch.cuda.get_device_properties(0)
    require("T4" in str(props.name), f"authorized device is T4, got {props.name}")
    free_before, total_before = torch.cuda.mem_get_info(0)
    require(int(total_before) >= 14 * 1024 ** 3 and int(free_before) >= 12 * 1024 ** 3,
            f"T4 memory gate failed before load: free={free_before} total={total_before}")

    backend = FrozenQwenNF4Backend("7b", args.model_path)
    backend.load()
    require(backend.load_metadata["attention_implementation"] == "sdpa", "attention implementation changed")
    require(backend.load_metadata["quantization"]["device_map"] == {"": 0}, "single-GPU device map changed")
    write_json(out / "backend_config.json", {
        "experiment_id": EXPERIMENT_ID,
        "backend_id": BACKEND_ID,
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "quantization": backend.load_metadata["quantization"],
        "attention_implementation": backend.load_metadata["attention_implementation"],
        "load_metadata": backend.load_metadata,
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
            "bitsandbytes": bitsandbytes.__version__,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
        },
    })
    memory_after_load = memory_stats(torch)
    write_json(out / "memory_after_load.json", memory_after_load)
    write_json(out / "input_contract.json", {
        "single_gpu": True,
        "visible_device_count": 1,
        "device": "cuda:0",
        "attention_implementation": "sdpa",
        "device_map": {"": 0},
        "no_attention_kernel_change": True,
        "no_offload": True,
        "image_preprocessing": "unchanged frozen Qwen2.5-VL processor",
        "generation": {"do_sample": False, "max_new_tokens": 8, "use_cache": True},
    })

    attempts = []
    success = True
    stop_reason = None
    for fixture in fixtures:
        row = fixture["row"]
        images = load_images(packet, row)
        request = ModelRequest(
            model_id=MODEL_ID,
            prompt=row["prompt"],
            image_hash=row["payload_sha256"],
            history_hash="sha256:" + hashlib.sha256((fixture["name"] + "-preflight").encode("utf-8")).hexdigest(),
            available_actions=LABELS,
            candidate_hash=row["payload_sha256"],
            decoding_seed=0,
            max_new_tokens=8,
            revision=MODEL_REVISION,
            dtype="nf4_float16_compute",
            backend_id=BACKEND_ID,
            do_sample=False,
            device="cuda",
            input_mode=row["input_mode"],
            images=tuple(images),
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        before = memory_stats(torch)
        attempt = {
            "attempt_index": fixture["attempt_index"],
            "name": fixture["name"],
            "condition": fixture["condition"],
            "source_request_id": fixture["source_request_id"],
            "sample_id": row["sample_id"],
            "synthetic": True,
            "scored": False,
            "reference_answer_read": False,
            "started_at": utc_now(),
            "status": "STARTED",
            "expected_total_tokens": fixture["expected_total_tokens"],
            "memory_before": before,
        }
        attempts_path = out / "attempts.jsonl"
        with attempts_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(attempt, sort_keys=True, ensure_ascii=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        call_started = time.perf_counter()
        try:
            response = backend.generate(request)
            call_seconds = time.perf_counter() - call_started
            after = memory_stats(torch)
            metadata = dict(backend.last_metadata)
            complete = int(response.output_tokens) >= 1
            grid = metadata.get("image_grid_thw")
            multimodal_ok = (
                metadata.get("image_seen") is True
                and metadata.get("vision_tensor_sha256") is not None
                and isinstance(grid, list)
                and len(grid) == EXPECTED_IMAGES[fixture["condition"]]
                and int(response.input_tokens) == fixture["expected_total_tokens"]
            )
            peak_headroom = int(after["total_bytes"]) - int(after["peak_allocated_bytes"])
            free_ok = int(after["free_bytes"]) >= MIN_FREE_AFTER_BYTES
            headroom_ok = peak_headroom >= MIN_PEAK_HEADROOM_BYTES
            result = dict(attempt)
            result.update({
                "status": "SUCCESS" if complete and multimodal_ok and free_ok and headroom_ok else "GATE_FAILED",
                "finished_at": utc_now(),
                "attempt_wall_seconds": call_seconds,
                "allocated_device_seconds": call_seconds,
                "output_tokens": int(response.output_tokens),
                "output_char_count": len(response.text),
                "output_text_sha256": hashlib.sha256(response.text.encode("utf-8")).hexdigest(),
                "complete_generation": complete,
                "multimodal_ok": multimodal_ok,
                "input_tokens": int(response.input_tokens),
                "image_grid_thw": grid,
                "vision_tensor_sha256": metadata.get("vision_tensor_sha256"),
                "vision_tensor_shape": metadata.get("vision_tensor_shape"),
                "gpu_time_s": float(metadata.get("gpu_time_s") or 0.0),
                "latency_ms": float(response.latency_ms),
                "memory_after": after,
                "peak_headroom_bytes": peak_headroom,
                "free_ok": free_ok,
                "headroom_ok": headroom_ok,
            })
        except Exception as exc:
            call_seconds = time.perf_counter() - call_started
            after = memory_stats(torch)
            result = dict(attempt)
            result.update({
                "status": "FAILED",
                "finished_at": utc_now(),
                "attempt_wall_seconds": call_seconds,
                "allocated_device_seconds": call_seconds,
                "error_type": type(exc).__name__,
                "error": str(exc)[:4000],
                "memory_after": after,
                "peak_headroom_bytes": int(after["total_bytes"]) - int(after["peak_allocated_bytes"]),
                "free_ok": int(after["free_bytes"]) >= MIN_FREE_AFTER_BYTES,
                "headroom_ok": int(after["total_bytes"]) - int(after["peak_allocated_bytes"]) >= MIN_PEAK_HEADROOM_BYTES,
            })
        with (out / "attempt_results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True, ensure_ascii=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        attempts.append(result)
        print(json.dumps({"attempt": fixture["attempt_index"], "source_request_id": fixture["source_request_id"],
                          "status": result["status"], "output_tokens": result.get("output_tokens"),
                          "input_tokens": result.get("input_tokens"), "peak_headroom_gib":
                          result["peak_headroom_bytes"] / 1024 ** 3}, sort_keys=True), flush=True)
        if result["status"] != "SUCCESS":
            success = False
            stop_reason = f"ATTEMPT_{fixture['attempt_index']}_{result['status']}"
            break

    elapsed = time.perf_counter() - started
    allocated_device_seconds = elapsed
    all_success = success and len(attempts) == MAX_ATTEMPTS and all(item["status"] == "SUCCESS" for item in attempts)
    summary = {
        "schema_version": "blink-sc-compact-cue-preflight-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "FEASIBLE" if all_success else "INFEASIBLE",
        "technical_gate_passed": bool(all_success),
        "started_at": started_at,
        "finished_at": utc_now(),
        "attempts_authorized": MAX_ATTEMPTS,
        "attempts_started": len(attempts),
        "attempts_succeeded": sum(1 for item in attempts if item["status"] == "SUCCESS"),
        "attempts_failed": sum(1 for item in attempts if item["status"] != "SUCCESS"),
        "scored_requests": 0,
        "reference_answers_read": False,
        "annotations_read": False,
        "stop_reason": stop_reason,
        "allocated_devices": 1,
        "wall_seconds": elapsed,
        "allocated_device_seconds": allocated_device_seconds,
        "allocated_device_hours": allocated_device_seconds / 3600.0,
        "budget_device_seconds": BUDGET_DEVICE_SECONDS,
        "within_budget": allocated_device_seconds <= BUDGET_DEVICE_SECONDS,
        "min_free_after_bytes": min((item["memory_after"]["free_bytes"] for item in attempts), default=None),
        "min_peak_headroom_bytes": min((item["peak_headroom_bytes"] for item in attempts), default=None),
        "attempts": attempts,
        "backend_config": json.loads((out / "backend_config.json").read_text(encoding="utf-8")),
    }
    write_json(out / "run_summary.json", summary)
    write_json(out / "gpu_accounting.json", {
        "allocated_devices": 1,
        "device_name": torch.cuda.get_device_name(0),
        "attempts": len(attempts),
        "wall_seconds": elapsed,
        "allocated_device_seconds": allocated_device_seconds,
        "allocated_device_hours": allocated_device_seconds / 3600.0,
        "budget_device_seconds": BUDGET_DEVICE_SECONDS,
        "within_budget": allocated_device_seconds <= BUDGET_DEVICE_SECONDS,
        "min_free_after_bytes": summary["min_free_after_bytes"],
        "min_peak_headroom_bytes": summary["min_peak_headroom_bytes"],
    })
    print(json.dumps({"status": summary["status"], "attempts": len(attempts),
                      "device_seconds": allocated_device_seconds,
                      "within_budget": summary["within_budget"],
                      "stop_reason": stop_reason}, sort_keys=True))
    return 0 if all_success else 2


if __name__ == "__main__":
    raise SystemExit(main())
