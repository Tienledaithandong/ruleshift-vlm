"""Bounded synthetic technical generation audit for G2 dual-T4 feasibility.

Only public manifest prompts and images are read.  No annotation, evaluator-only
file, or reference answer is read, and no BLINK request is scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.agents.vlm_backend import ModelRequest  # noqa: E402
from ruleshift.agents.vlm_dual_nf4_backend import DualT4QwenNF4Backend  # noqa: E402

EXPERIMENT = "blink_sc_g2_memory_feasibility_v1"
MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R2": 3, "R3": 2}
LABELS = ("A", "B", "C", "D")
MAX_ATTEMPTS = 4
GPU_BUDGET_SECONDS = 900.0
SAFETY_FREE_BYTES = 1024 ** 3
MAX_WALL_SECONDS = 430.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_images(packet, row):
    images = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        if sha256_file(path) != digest:
            raise ValueError("image hash mismatch: " + relative)
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    if len(images) != EXPECTED_IMAGES[row["condition"]]:
        raise ValueError("image count changed: " + row["request_id"])
    return images


def visual_tokens(grid, merge_size):
    return sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid)


def processor_audit(processor, packet, manifest):
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))
    patch_size = int(getattr(processor.image_processor, "patch_size", 14))
    records = []
    for index, row in enumerate(manifest["requests"], start=1):
        images = load_images(packet, row)
        content = [{"type": "text", "text": row["prompt"]}]
        content.extend({"type": "image", "image": Image.fromarray(image)} for image in images)
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        grid = rendered.get("image_grid_thw")
        grid_list = grid.detach().cpu().tolist() if grid is not None else []
        visual = visual_tokens(grid_list, merge_size)
        pixel_values = rendered.get("pixel_values")
        records.append({
            "index": index,
            "request_id": row["request_id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "image_count": len(images),
            "image_paths": list(row["image_paths"]),
            "image_sha256s": list(row["image_sha256s"]),
            "original_images": [{"width": int(image.shape[1]), "height": int(image.shape[0])} for image in images],
            "image_grid_thw": grid_list,
            "processed_images": [
                {"width": int(w * patch_size), "height": int(h * patch_size), "grid": [int(t), int(h), int(w)]}
                for t, h, w in grid_list
            ],
            "pixel_values_shape": list(pixel_values.shape) if pixel_values is not None else None,
            "pixel_values_dtype": str(pixel_values.dtype) if pixel_values is not None else None,
            "input_ids_shape": list(rendered["input_ids"].shape),
            "total_sequence_tokens": int(rendered["input_ids"].shape[-1]),
            "visual_tokens": int(visual),
            "text_tokens": int(rendered["input_ids"].shape[-1]) - int(visual),
            "max_new_tokens": int(row["max_new_tokens"]),
            "prompt_sha256": row["prompt_sha256"],
            "payload_sha256": row["payload_sha256"],
        })
    by_condition = {}
    for condition in ("R0", "R1", "R2", "R3"):
        rows = [record for record in records if record["condition"] == condition]
        by_condition[condition] = {
            "count": len(rows),
            "total_sequence_tokens_max": max((row["total_sequence_tokens"] for row in rows), default=0),
            "visual_tokens_max": max((row["visual_tokens"] for row in rows), default=0),
            "text_tokens_max": max((row["text_tokens"] for row in rows), default=0),
        }
    worst_three = max((row for row in records if row["condition"] == "R2"), key=lambda row: (row["total_sequence_tokens"], row["visual_tokens"]))
    worst_two = max((row for row in records if row["condition"] in ("R1", "R3")), key=lambda row: (row["total_sequence_tokens"], row["visual_tokens"]))
    return {
        "schema_version": "blink-sc-g2-workload-audit-v1",
        "experiment_id": EXPERIMENT,
        "manifest_sha256": MANIFEST_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "processor_class": type(processor).__name__,
        "image_processor_class": type(processor.image_processor).__name__,
        "processor_settings": {
            "merge_size": merge_size,
            "patch_size": patch_size,
            "temporal_patch_size": int(getattr(processor.image_processor, "temporal_patch_size", 1)),
            "do_resize": bool(getattr(processor.image_processor, "do_resize", False)),
            "do_normalize": bool(getattr(processor.image_processor, "do_normalize", False)),
            "do_rescale": bool(getattr(processor.image_processor, "do_rescale", False)),
            "resample": int(getattr(processor.image_processor, "resample", 0)),
            "image_mean": list(getattr(processor.image_processor, "image_mean", [])),
            "image_std": list(getattr(processor.image_processor, "image_std", [])),
        },
        "records": records,
        "by_condition": by_condition,
        "worst_cases": {
            "worst_two_image": {key: worst_two[key] for key in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
            "worst_three_image": {key: worst_three[key] for key in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
        },
        "reference_answers_read": False,
        "scored_requests": 0,
        "generation_performed": False,
    }


def build_fixtures(manifest, audit):
    rows = {row["request_id"]: row for row in manifest["requests"]}
    fixtures = []
    for name, spec in (("three_image_worst", audit["worst_cases"]["worst_three_image"]), ("two_image_worst", audit["worst_cases"]["worst_two_image"])):
        row = rows[spec["request_id"]]
        fixtures.append({
            "fixture": name,
            "source_request_id": row["request_id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "image_count": len(row["image_paths"]),
            "image_paths": list(row["image_paths"]),
            "image_sha256s": list(row["image_sha256s"]),
            "prompt_sha256": row["prompt_sha256"],
            "payload_sha256": row["payload_sha256"],
            "max_new_tokens": 8,
            "expected_sequence_tokens": int(spec["total_sequence_tokens"]),
            "expected_visual_tokens": int(spec["visual_tokens"]),
            "expected_text_tokens": int(spec["text_tokens"]),
            "expected_image_grid_thw": spec["image_grid_thw"],
            "synthetic": True,
            "scored": False,
        })
    return fixtures


def memory_snapshot(torch):
    result = []
    for index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        result.append({
            "device": index,
            "name": torch.cuda.get_device_name(index),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--allocated-devices", type=int, default=2)
    parser.add_argument("--max-wall-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args()
    wall_cap = float(args.max_wall_seconds)
    if not 30.0 <= wall_cap <= MAX_WALL_SECONDS:
        raise ValueError("max-wall-seconds must be between 30 and 430")
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    packet = args.packet.resolve()
    attempts_path = out / "attempts.jsonl"
    results_path = out / "attempt_results.jsonl"
    if attempts_path.exists() or results_path.exists():
        raise RuntimeError("output directory already contains attempt records")
    summary = {
        "schema_version": "blink-sc-g2-memory-feasibility-v1",
        "experiment_id": EXPERIMENT,
        "started_at": utc_now(),
        "status": "STARTING",
        "request_cap": 0,
        "scored_requests": 0,
        "synthetic_attempt_cap": MAX_ATTEMPTS,
        "allocated_devices": int(args.allocated_devices),
        "gpu_budget_device_seconds": GPU_BUDGET_SECONDS,
        "gpu_budget_device_hours": GPU_BUDGET_SECONDS / 3600.0,
        "wall_cap_seconds": wall_cap,
        "automatic_retries": 0,
    }
    write_json(out / "run_summary.json", summary)
    try:
        require(args.allocated_devices == 2, "exactly two allocated devices are required")
        require(sha256_file(packet / "request_manifest.json") == MANIFEST_SHA256, "request manifest changed")
        manifest = json.loads((packet / "request_manifest.json").read_text(encoding="utf-8"))
        require(len(manifest.get("requests", [])) == 96, "request count changed")
        for condition in ("R0", "R1", "R2", "R3"):
            require(sum(row["condition"] == condition for row in manifest["requests"]) == 24, condition + " count changed")
        backend = DualT4QwenNF4Backend(args.snapshot)
        backend.load_processor_only()
        audit = processor_audit(backend._processor, packet, manifest)
        write_json(out / "workload_audit.json", audit)
        fixtures = build_fixtures(manifest, audit)
        write_json(out / "fixtures.json", {"fixtures": fixtures, "reference_answers_read": False, "scored_requests": 0})
        summary.update({"workload_audit": audit["by_condition"], "worst_cases": audit["worst_cases"], "fixtures": fixtures, "status": "AUDIT_COMPLETE"})
        write_json(out / "run_summary.json", summary)
        backend.load()
        write_json(out / "device_map.json", {
            "device_map_policy": backend.load_metadata["device_map_policy"],
            "hf_device_map": backend.load_metadata["hf_device_map"],
            "module_devices": backend.quantization_audit["module_devices"],
            "quantized_modules_by_device": backend.quantization_audit["quantized_modules_by_device"],
            "parameter_device_counts": backend.quantization_audit["parameter_device_counts"],
            "parameter_dtype_counts": backend.quantization_audit["parameter_dtype_counts"],
            "parameter_numel_by_device": backend.quantization_audit["parameter_numel_by_device"],
            "attention_implementation": backend.load_metadata["attention_implementation"],
            "vision_attention_implementation": backend.load_metadata["vision_attention_implementation"],
        })
        write_json(out / "memory_after_load.json", {"devices_after": backend.load_metadata["devices_after"], "devices_before": backend.load_metadata["devices_before"]})
        torch = __import__("torch")
        summary.update({
            "model": {"backend_id": backend.backend_id, "model_id": backend.model_id, "revision": backend.revision, "load_seconds": backend.load_seconds, "load_metadata": backend.load_metadata, "quantization_audit": backend.quantization_audit},
            "runtime": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "transformers": __import__("transformers").__version__, "accelerate": __import__("accelerate").__version__, "bitsandbytes": __import__("bitsandbytes").__version__, "cuda": torch.version.cuda, "gpu_names": [torch.cuda.get_device_name(i) for i in range(2)]},
            "status": "MODEL_LOADED",
        })
        write_json(out / "run_summary.json", summary)
        rows = {row["request_id"]: row for row in manifest["requests"]}
        fixture_map = {fixture["fixture"]: fixture for fixture in fixtures}
        plans = [
            ("three_image_worst_default_sdpa", "three_image_worst", False),
            ("three_image_worst_forced_efficient_sdpa", "three_image_worst", True),
            ("three_image_worst_forced_efficient_sdpa_repeat", "three_image_worst", True),
            ("two_image_worst_forced_efficient_sdpa", "two_image_worst", True),
        ]
        require(len(plans) == MAX_ATTEMPTS, "attempt plan changed")
        attempt_records = []
        feasibility = True
        stop_reason = "ATTEMPT_CAP"
        for index, (name, fixture_name, force_efficient) in enumerate(plans, start=1):
            elapsed = time.perf_counter() - started
            if elapsed >= wall_cap or elapsed * 2.0 >= GPU_BUDGET_SECONDS:
                stop_reason = "WALL_OR_GPU_BUDGET"
                feasibility = False
                break
            fixture = fixture_map[fixture_name]
            row = rows[fixture["source_request_id"]]
            images = load_images(packet, row)
            require(len(images) == fixture["image_count"], "fixture image count changed")
            backend.force_efficient_attention = force_efficient
            before = memory_snapshot(torch)
            append_jsonl(attempts_path, {
                "attempt_index": index,
                "attempt_name": name,
                "fixture": fixture_name,
                "source_request_id": row["request_id"],
                "condition": row["condition"],
                "started_at": utc_now(),
                "status": "STARTED",
                "attention_policy": "sdpa_efficient_attention_forced" if force_efficient else "sdpa_default",
                "force_efficient_attention": force_efficient,
                "max_new_tokens": 8,
                "image_count": len(images),
                "image_paths": list(row["image_paths"]),
                "image_sha256s": list(row["image_sha256s"]),
                "prompt_sha256": row["prompt_sha256"],
                "expected_sequence_tokens": fixture["expected_sequence_tokens"],
                "expected_visual_tokens": fixture["expected_visual_tokens"],
                "expected_image_grid_thw": fixture["expected_image_grid_thw"],
                "memory_before": before,
                "model_loaded": backend.is_loaded,
                "synthetic": True,
                "scored": False,
            })
            request = ModelRequest(
                model_id=MODEL_ID,
                prompt=row["prompt"],
                image_hash=row["payload_sha256"],
                history_hash="sha256:" + sha256_bytes((row["request_id"] + "-feasibility").encode()),
                available_actions=tuple(LABELS),
                candidate_hash=row["payload_sha256"],
                decoding_seed=0,
                max_new_tokens=8,
                revision=MODEL_REVISION,
                dtype="nf4_float16_compute",
                backend_id=backend.backend_id,
                do_sample=False,
                device="cuda",
                input_mode=row["input_mode"],
                images=images,
            )
            attempt_started = time.perf_counter()
            try:
                response = backend.generate(request)
                attempt_wall = time.perf_counter() - attempt_started
                after = memory_snapshot(torch)
                metadata = dict(backend.last_metadata)
                min_free = min(item["free_bytes"] for item in after)
                result = {
                    "attempt_index": index,
                    "attempt_name": name,
                    "fixture": fixture_name,
                    "source_request_id": row["request_id"],
                    "status": "SUCCESS",
                    "finished_at": utc_now(),
                    "attempt_wall_seconds": attempt_wall,
                    "generation_wall_seconds": metadata.get("gpu_time_s"),
                    "raw_text": response.text,
                    "output_tokens": int(response.output_tokens),
                    "input_tokens": int(response.input_tokens),
                    "attention_mode": metadata.get("attention_mode"),
                    "input_device_audit": metadata.get("input_device_audit"),
                    "image_grid_thw": metadata.get("image_grid_thw"),
                    "vision_tensor_shape": metadata.get("vision_tensor_shape"),
                    "device_memory": metadata.get("device_memory"),
                    "memory_after": after,
                    "min_free_bytes_after": int(min_free),
                    "safety_free_ok": bool(min_free >= SAFETY_FREE_BYTES),
                    "allocated_device_seconds": float(attempt_wall * 2.0),
                    "synthetic": True,
                    "scored": False,
                    "reference_answer_read": False,
                }
                append_jsonl(results_path, result)
                attempt_records.append(result)
                print(json.dumps({"attempt": index, "name": name, "status": "SUCCESS", "min_free_bytes": int(min_free)}, sort_keys=True), flush=True)
                if force_efficient and not result["safety_free_ok"]:
                    feasibility = False
                    stop_reason = "SAFETY_MARGIN_FAILED"
                    break
            except Exception as exc:
                attempt_wall = time.perf_counter() - attempt_started
                after = memory_snapshot(torch)
                result = {
                    "attempt_index": index,
                    "attempt_name": name,
                    "fixture": fixture_name,
                    "source_request_id": row["request_id"],
                    "status": "FAILED",
                    "finished_at": utc_now(),
                    "attempt_wall_seconds": attempt_wall,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "memory_after": after,
                    "min_free_bytes_after": int(min(item["free_bytes"] for item in after)),
                    "allocated_device_seconds": float(attempt_wall * 2.0),
                    "synthetic": True,
                    "scored": False,
                    "reference_answer_read": False,
                }
                append_jsonl(results_path, result)
                attempt_records.append(result)
                print(json.dumps({"attempt": index, "name": name, "status": "FAILED", "error_type": result["error_type"]}, sort_keys=True), flush=True)
                if not force_efficient:
                    continue
                feasibility = False
                stop_reason = "FORCED_EFFICIENT_FAILED"
                break
        elapsed = time.perf_counter() - started
        allocated_device_seconds = float(elapsed * 2.0)
        success_three = [record for record in attempt_records if record.get("status") == "SUCCESS" and record.get("fixture") == "three_image_worst"]
        success_two = [record for record in attempt_records if record.get("status") == "SUCCESS" and record.get("fixture") == "two_image_worst"]
        peaks = {}
        for device in range(2):
            peaks[str(device)] = int(max((record.get("memory_after", [{}, {}])[device].get("peak_allocated_bytes", 0) for record in attempt_records if record.get("status") == "SUCCESS"), default=0))
        repeated = [record.get("memory_after", [{}, {}])[1].get("peak_allocated_bytes", 0) for record in success_three]
        accumulation = (max(repeated) - min(repeated)) if len(repeated) >= 2 else None
        feasible = bool(
            feasibility
            and len(success_three) >= 1
            and len(success_two) >= 1
            and any(record.get("attention_mode") == "sdpa_efficient_attention_forced" for record in success_three)
            and all(record.get("safety_free_ok") for record in attempt_records if record.get("status") == "SUCCESS")
            and (accumulation is None or accumulation < 1024 ** 3)
            and allocated_device_seconds <= GPU_BUDGET_SECONDS
        )
        summary.update({
            "status": "FEASIBLE" if feasible else "INFEASIBLE",
            "feasible": feasible,
            "stop_reason": stop_reason,
            "finished_at": utc_now(),
            "wall_seconds": elapsed,
            "allocated_device_seconds": allocated_device_seconds,
            "allocated_device_hours": allocated_device_seconds / 3600.0,
            "gpu_budget_ok": allocated_device_seconds <= GPU_BUDGET_SECONDS,
            "attempts_started": len(attempt_records),
            "attempts_succeeded": sum(record.get("status") == "SUCCESS" for record in attempt_records),
            "attempts_failed": sum(record.get("status") == "FAILED" for record in attempt_records),
            "attempt_records": attempt_records,
            "worst_case_success": bool(success_three and success_two),
            "worst_peak_allocated_by_device": peaks,
            "three_image_repeat_peak_bytes_by_device1": repeated,
            "three_image_repeat_peak_delta_bytes": int(accumulation) if accumulation is not None else None,
            "safety_free_bytes_required": SAFETY_FREE_BYTES,
            "scored_requests": 0,
            "synthetic_attempts": len(attempt_records),
            "reference_answers_read": False,
        })
        write_json(out / "run_summary.json", summary)
        write_json(out / "gpu_accounting.json", {
            "kernel_wall_seconds": elapsed,
            "allocated_devices": 2,
            "allocated_device_seconds": allocated_device_seconds,
            "allocated_device_hours": allocated_device_seconds / 3600.0,
            "budget_device_seconds": GPU_BUDGET_SECONDS,
            "budget_device_hours": GPU_BUDGET_SECONDS / 3600.0,
            "model_load_seconds": backend.load_seconds,
            "model_load_device_seconds": float(backend.load_seconds * 2.0),
            "per_attempt": [{"attempt_index": record["attempt_index"], "name": record["attempt_name"], "status": record["status"], "wall_seconds": record["attempt_wall_seconds"], "allocated_device_seconds": record["allocated_device_seconds"]} for record in attempt_records],
            "scored_requests": 0,
        })
        write_json(out / "memory_by_device.json", {"load": backend.load_metadata["devices_after"], "attempts": attempt_records, "worst_peak_allocated_by_device": peaks})
        print(json.dumps({"status": summary["status"], "feasible": feasible, "device_seconds": allocated_device_seconds, "device_hours": allocated_device_seconds / 3600.0, "stop_reason": stop_reason}, sort_keys=True), flush=True)
        return 0 if feasible else 2
    except Exception as exc:
        summary.update({"status": "TECHNICAL_FAILURE", "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(), "finished_at": utc_now(), "wall_seconds": time.perf_counter() - started})
        write_json(out / "run_summary.json", summary)
        print("TECHNICAL_FAILURE " + str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
