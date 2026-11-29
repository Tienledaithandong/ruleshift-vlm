"""Execute the frozen 96-request SC G2 VLM packet exactly once on one T4.

No training, no retries, no labels.  The frozen request manifest is read-only;
every response (including invalid text) is appended to responses.jsonl before
the next request starts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.agents.vlm_backend import ModelRequest  # noqa: E402
from ruleshift.agents.vlm_nf4_backend import FrozenQwenNF4Backend  # noqa: E402

EXPERIMENT = "blink_representation_controlled_sc_only_v1"
CONDITIONS = ("R0", "R1", "R2", "R3")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R2": 3, "R3": 2}
LABELS = ("A", "B", "C", "D")
MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"
REQUEST_CAP = 96
GPU_BUDGET_DEVICE_SECONDS = 7200
WALL_CAP_SECONDS = 3300


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_answer(text: str) -> dict:
    stripped = text.strip()
    strict = re.fullmatch(r"\(([A-H])\)", stripped)
    if strict and strict.group(1) in LABELS:
        return {"label": "(" + strict.group(1) + ")", "valid": True, "parse_mode": "strict", "strict_format": True}
    matches = re.findall(r"\(([A-H])\)", text)
    if matches and matches[-1] in LABELS:
        return {"label": "(" + matches[-1] + ")", "valid": True, "parse_mode": "official_last_label", "strict_format": False}
    return {"label": None, "valid": False, "parse_mode": "invalid", "strict_format": False}


def verify_request(packet: Path, row: dict) -> dict:
    require(row["condition"] in CONDITIONS, "bad condition")
    require(row["executed"] is False, "request already executed")
    require(row["request_id"] == f"{row['sample_id']}-{row['condition'].lower()}", "bad request ID")
    require(row["max_new_tokens"] == 8, "max_new_tokens changed")
    expected = {key: value for key, value in row.items() if key != "payload_sha256"}
    require(sha256_bytes(canonical_bytes(expected)) == row["payload_sha256"], "payload hash mismatch")
    require(sha256_text(row["prompt"]) == row["prompt_sha256"], "prompt hash mismatch")
    require(len(row["image_paths"]) == EXPECTED_IMAGES[row["condition"]], "image count changed")
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")
    return row


def load_images(packet: Path, row: dict) -> tuple:
    arrays = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            require(rgb.width > 0 and rgb.height > 0, "empty image")
            arrays.append(np.asarray(rgb, dtype=np.uint8))
    return tuple(arrays)


def image_hash(row: dict) -> str:
    if not row["image_sha256s"]:
        return "sha256:" + sha256_text("text-only")
    return "sha256:" + sha256_text(",".join(row["image_sha256s"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "request_id", "sample_id", "condition", "valid", "label", "parse_mode",
        "strict_format", "input_tokens", "output_tokens", "visual_tokens",
        "latency_ms", "gpu_time_s", "raw_text",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def checksums(root: Path) -> None:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            entries.append(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}")
    (root / "checksums.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--allocated-devices", type=int, default=2)
    args = parser.parse_args(argv)

    packet = args.packet.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    started = time.perf_counter()
    summary = {
        "schema_version": "blink-sc-g2-run-v1",
        "experiment_id": EXPERIMENT,
        "status": "STARTING",
        "started_at": started_at,
        "request_cap": REQUEST_CAP,
        "automatic_retries": 0,
        "allocated_devices": args.allocated_devices,
        "gpu_budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
        "wall_cap_seconds": WALL_CAP_SECONDS,
    }
    write_json(out / "run_summary.json", summary)
    responses_path = out / "responses.jsonl"
    responses_path.write_text("", encoding="utf-8")

    backend = None
    responses = []
    try:
        require(sha256_file(packet / "request_manifest.json") == MANIFEST_SHA256, "request manifest changed")
        manifest = read_json(packet / "request_manifest.json")
        require(manifest["executable"] is True, "manifest not executable")
        require(manifest["request_cap"] == REQUEST_CAP, "request cap changed")
        require(len(manifest["requests"]) == REQUEST_CAP, "wrong request count")
        require(len({row["request_id"] for row in manifest["requests"]}) == REQUEST_CAP, "duplicate request IDs")
        require(Counter(row["condition"] for row in manifest["requests"]) == {condition: 24 for condition in CONDITIONS}, "condition balance changed")
        for row in manifest["requests"]:
            verify_request(packet, row)
        summary.update({"status": "PREFLIGHTED", "packet": str(packet), "snapshot": str(args.snapshot), "request_count": len(manifest["requests"])})
        write_json(out / "run_summary.json", summary)

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        backend = FrozenQwenNF4Backend("7b", args.snapshot)
        load_started = time.perf_counter()
        backend.load()
        load_seconds = time.perf_counter() - load_started
        torch = __import__("torch")
        base_alloc = int(torch.cuda.max_memory_allocated())
        base_reserved = int(torch.cuda.max_memory_reserved())
        summary["model"] = {
            "backend_id": backend.backend_id,
            "model_id": backend.model_id,
            "revision": backend.revision,
            "load_seconds": load_seconds,
            "load_metadata": backend.load_metadata,
            "quantization_audit": backend.quantization_audit,
        }
        summary["runtime"] = {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": __import__("torch").__version__,
            "transformers": __import__("transformers").__version__,
            "bitsandbytes": __import__("bitsandbytes").__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            "visible_cuda_devices": int(torch.cuda.device_count()),
        }
        summary["status"] = "EXECUTING"
        write_json(out / "run_summary.json", summary)

        processor = backend._processor
        merge_size = int(getattr(processor.image_processor, "merge_size", 2))
        by_condition = defaultdict(list)
        global_peak_alloc = base_alloc
        global_peak_reserved = base_reserved
        active_gpu_seconds = 0.0
        for index, row in enumerate(manifest["requests"], start=1):
            elapsed = time.perf_counter() - started
            require(elapsed < WALL_CAP_SECONDS, f"wall cap reached before request {index}")
            images = load_images(packet, row)
            require(len(images) == EXPECTED_IMAGES[row["condition"]], "runtime image count changed")
            request = ModelRequest(
                model_id=MODEL_ID,
                prompt=row["prompt"],
                image_hash=image_hash(row),
                history_hash="sha256:" + sha256_text(row["request_id"]),
                available_actions=tuple(LABELS),
                candidate_hash=row["payload_sha256"],
                decoding_seed=0,
                max_new_tokens=8,
                revision=MODEL_REVISION,
                dtype="nf4_float16_compute",
                backend_id=BACKEND_ID,
                do_sample=False,
                device="cuda",
                input_mode=row["input_mode"],
                images=images if images else None,
            )
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            call_started = time.perf_counter()
            response = backend.generate(request)
            call_seconds = time.perf_counter() - call_started
            metadata = dict(backend.last_metadata)
            peak_alloc = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            global_peak_alloc = max(global_peak_alloc, peak_alloc)
            global_peak_reserved = max(global_peak_reserved, peak_reserved)
            active_gpu_seconds += float(metadata.get("gpu_time_s") or 0.0)
            grid = metadata.get("image_grid_thw")
            expected_images = EXPECTED_IMAGES[row["condition"]]
            if expected_images == 0:
                require(metadata.get("vision_tensor_sha256") is None, f"{row['request_id']} unexpectedly received pixels")
                require(grid is None, f"{row['request_id']} unexpectedly received an image grid")
                visual_tokens = 0
            else:
                require(metadata.get("vision_tensor_sha256") is not None, f"{row['request_id']} received no vision tensor")
                require(metadata.get("vision_tensor_shape"), f"{row['request_id']} has no vision tensor shape")
                require(isinstance(grid, list) and len(grid) == expected_images, f"{row['request_id']} image grid count mismatch: {grid!r}")
                visual_tokens = sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid)
            parsed = parse_answer(response.text)
            record = {
                "request_id": row["request_id"],
                "sample_id": row["sample_id"],
                "condition": row["condition"],
                "input_mode": row["input_mode"],
                "prompt_sha256": row["prompt_sha256"],
                "payload_sha256": row["payload_sha256"],
                "image_paths": row["image_paths"],
                "image_sha256s": row["image_sha256s"],
                "raw_text": response.text,
                "text": response.text,
                "parsed": parsed,
                "input_tokens": int(response.input_tokens),
                "output_tokens": int(response.output_tokens),
                "visual_tokens": int(visual_tokens),
                "text_tokens": int(response.input_tokens) - int(visual_tokens),
                "latency_ms": float(call_seconds * 1000.0),
                "gpu_time_s": float(metadata.get("gpu_time_s") or 0.0),
                "vision_tensor_sha256": metadata.get("vision_tensor_sha256"),
                "vision_tensor_shape": metadata.get("vision_tensor_shape"),
                "image_grid_thw": grid,
                "image_seen": bool(metadata.get("image_seen")),
                "peak_allocated_bytes": peak_alloc,
                "peak_reserved_bytes": peak_reserved,
                "executed": True,
            }
            responses.append(record)
            by_condition[row["condition"]].append(record)
            with responses_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            print(json.dumps({"index": index, "request_id": row["request_id"], "valid": parsed["valid"], "label": parsed["label"]}), flush=True)
        elapsed = time.perf_counter() - started
        summary["status"] = "COMPLETE"
        summary["finished_at"] = utc_now()
        summary["wall_seconds"] = elapsed
        summary["attempted"] = len(responses)
        summary["completed"] = len(responses)
        summary["remaining"] = REQUEST_CAP - len(responses)
        summary["valid"] = sum(row["parsed"]["valid"] for row in responses)
        summary["invalid"] = sum(not row["parsed"]["valid"] for row in responses)
        summary["by_condition"] = {
            condition: {
                "requests": len(by_condition[condition]),
                "valid": sum(row["parsed"]["valid"] for row in by_condition[condition]),
                "invalid": sum(not row["parsed"]["valid"] for row in by_condition[condition]),
                "input_tokens": sum(row["input_tokens"] for row in by_condition[condition]),
                "output_tokens": sum(row["output_tokens"] for row in by_condition[condition]),
                "visual_tokens": sum(row["visual_tokens"] for row in by_condition[condition]),
                "latency_ms": sum(row["latency_ms"] for row in by_condition[condition]),
                "gpu_time_s": sum(row["gpu_time_s"] for row in by_condition[condition]),
            }
            for condition in CONDITIONS
        }
        summary["answer_distribution"] = {
            condition: dict(Counter(row["parsed"]["label"] for row in by_condition[condition]))
            for condition in CONDITIONS
        }
        summary["accounting"] = {
            "authorized_requests": REQUEST_CAP,
            "attempted_requests": len(responses),
            "completed_requests": len(responses),
            "automatic_retries": 0,
            "executed_once": True,
            "allocated_devices": args.allocated_devices,
            "wall_seconds": elapsed,
            "allocated_device_seconds": elapsed * args.allocated_devices,
            "allocated_device_hours": elapsed * args.allocated_devices / 3600.0,
            "gpu_active_seconds": active_gpu_seconds,
            "model_load_seconds": load_seconds,
            "peak_allocated_bytes": global_peak_alloc,
            "peak_reserved_bytes": global_peak_reserved,
            "budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
            "within_budget": elapsed * args.allocated_devices <= GPU_BUDGET_DEVICE_SECONDS,
        }
        write_json(out / "run_summary.json", summary)
        write_json(out / "predictions.json", responses)
        write_json(out / "responses_by_sample.json", {
            sample: [row for row in responses if row["sample_id"] == sample]
            for sample in sorted({row["sample_id"] for row in responses})
        })
        write_csv(out / "predictions.csv", responses)
        write_json(out / "kernel_usage.json", {
            "started_at": started_at,
            "finished_at": summary["finished_at"],
            "wall_seconds": elapsed,
            "allocated_devices": args.allocated_devices,
            "allocated_device_seconds": elapsed * args.allocated_devices,
            "allocated_device_hours": elapsed * args.allocated_devices / 3600.0,
            "gpu_active_seconds": active_gpu_seconds,
            "model_load_seconds": load_seconds,
            "peak_allocated_bytes": global_peak_alloc,
            "peak_reserved_bytes": global_peak_reserved,
            "budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
            "within_budget": elapsed * args.allocated_devices <= GPU_BUDGET_DEVICE_SECONDS,
        })
        write_json(out / "run_summary.json", summary)
        checksums(out)
        return 0
    except Exception as exc:
        summary["status"] = "TECHNICAL_FAILURE" if not summary.get("status") == "COMPLETE" else "COMPLETE"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["finished_at"] = utc_now()
        summary["wall_seconds"] = time.perf_counter() - started
        summary["attempted"] = len(responses)
        summary["completed"] = len(responses)
        summary["remaining"] = REQUEST_CAP - len(responses)
        summary["valid"] = sum(row["parsed"]["valid"] for row in responses)
        summary["invalid"] = sum(not row["parsed"]["valid"] for row in responses)
        summary["automatic_retries"] = 0
        write_json(out / "run_summary.json", summary)
        write_json(out / "predictions.json", responses)
        write_csv(out / "predictions.csv", responses)
        try:
            checksums(out)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
