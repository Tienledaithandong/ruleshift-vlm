"""Execute the frozen 72-request compact-cue scientific packet exactly once.

One request per frozen manifest row. Every attempt is recorded and fsynced before
backend.generate(); no automatic retries, no manifest mutation, no evaluator read.
The run stops on the first technical, integrity, provenance, leakage, VRAM, wall,
or budget violation. Raw responses are preserved as JSONL.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import re
import shutil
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

EXPERIMENT_ID = "blink_sc_compact_cue_utility_v1"
CONDITIONS = ("R0", "R1", "R3")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R3": 2}
LABELS = ("A", "B", "C", "D")
REQUEST_CAP = 72
GPU_BUDGET_DEVICE_SECONDS = 7200.0
WALL_CAP_SECONDS = 6600.0
MIN_FREE_AFTER_BYTES = 512 * 1024 * 1024
MIN_PEAK_HEADROOM_BYTES = 1024 * 1024 * 1024

MANIFEST_SHA256 = "3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125"
BACKEND_CONFIG_SHA256 = "a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47"
TECHNICAL_GATE_SHA256 = "86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca"
PACKET_CHECKSUMS_SHA256 = "27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0"
SUPPLIED_PACKET_CHECKSUMS_SHA256 = "27097535216d498e530cc052de989bdab4fe6560ebf081fffb437255d393ca0"
AUTHORIZATION_SHA256 = "896df9c308b8fa2160e5b3eeeaf11e74be68df04226adebbc6e07e1501a715a1"
AUTHORIZATION_CORRECTION_SHA256 = "54b99411133383c396f47a696b9a72c5a267bcbd96b43c96f62471fadef3c594"
AUDIT_SHA256 = "3e954085456d1a3a9f3c5cf36631973c804922e17c2723c1109f15484029b6cd"
PARENT_MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"


def utc_now() -> str:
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
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def append_jsonl(path: Path, value) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def parse_answer(text: str) -> dict:
    stripped = text.strip()
    strict = re.fullmatch(r"\(([A-H])\)", stripped)
    if strict and strict.group(1) in LABELS:
        return {"label": "(" + strict.group(1) + ")", "valid": True, "parse_mode": "strict", "strict_format": True}
    matches = re.findall(r"\(([A-H])\)", text)
    if matches and matches[-1] in LABELS:
        return {"label": "(" + matches[-1] + ")", "valid": True, "parse_mode": "official_last_label", "strict_format": False}
    return {"label": None, "valid": False, "parse_mode": "invalid", "strict_format": False}


def image_hash(row: dict) -> str:
    if not row["image_sha256s"]:
        return "sha256:" + sha256_text("text-only")
    return "sha256:" + sha256_text(",".join(row["image_sha256s"]))


def load_images(packet: Path, row: dict) -> tuple:
    arrays = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            require(rgb.width > 0 and rgb.height > 0, "empty image")
            arrays.append(np.asarray(rgb, dtype=np.uint8))
    return tuple(arrays)


def verify_manifest_row(packet: Path, row: dict) -> None:
    require(row["condition"] in CONDITIONS, "bad condition")
    require(row["executed"] is False, "request already executed")
    require(row["request_id"] == f"{row['sample_id']}-{row['condition'].lower()}", "bad request ID")
    require(row["max_new_tokens"] == 8, "max_new_tokens changed")
    expected = {key: value for key, value in row.items() if key != "payload_sha256"}
    require(sha256_bytes(canonical_bytes(expected)) == row["payload_sha256"], "payload hash mismatch")
    require(sha256_text(row["prompt"]) == row["prompt_sha256"], "prompt hash mismatch")
    require(len(row["image_paths"]) == EXPECTED_IMAGES[row["condition"]], "image count changed")
    require(len(row["image_sha256s"]) == len(row["image_paths"]), "image hash count changed")
    require(row["input_mode"] == ("text" if row["condition"] == "R0" else "rgb"), "input mode changed")
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")


def verify_checksum_manifest(root: Path, checksum_path: Path, expected_sha256: str) -> dict:
    require(sha256_file(checksum_path) == expected_sha256, "packet checksum manifest changed")
    entries = []
    seen = set()
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        require(relative not in seen, f"duplicate checksum entry: {relative}")
        seen.add(relative)
        path = (root / relative).resolve()
        require(str(path).startswith(str(root.resolve()) + os.sep), f"unsafe checksum path: {relative}")
        require(path.is_file(), f"checksummed file missing: {relative}")
        require(sha256_file(path) == digest, f"checksum mismatch: {relative}")
        entries.append(relative)
    require(len(entries) == 21, f"expected 21 frozen packet files, got {len(entries)}")
    return {"checksum_manifest_sha256": expected_sha256, "verified_file_count": len(entries), "files": entries}


def memory_stats(torch) -> dict:
    free, total = torch.cuda.mem_get_info(0)
    allocated = int(torch.cuda.memory_allocated(0))
    reserved = int(torch.cuda.memory_reserved(0))
    peak_allocated = int(torch.cuda.max_memory_allocated(0))
    peak_reserved = int(torch.cuda.max_memory_reserved(0))
    return {
        "free_bytes": int(free),
        "total_bytes": int(total),
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_headroom_bytes": int(total) - peak_allocated,
        "reserved_headroom_bytes": int(total) - peak_reserved,
    }


def verify_frozen(args) -> dict:
    require(sha256_file(args.manifest) == MANIFEST_SHA256, "frozen request manifest hash mismatch")
    require(sha256_file(args.backend_config) == BACKEND_CONFIG_SHA256, "backend config hash mismatch")
    require(sha256_file(args.technical_gate) == TECHNICAL_GATE_SHA256, "technical gate hash mismatch")
    require(sha256_file(args.audit) == AUDIT_SHA256, "workload audit hash mismatch")
    require(sha256_file(args.authorization) == AUTHORIZATION_SHA256, "authorization record hash mismatch")
    require(sha256_file(args.authorization_correction) == AUTHORIZATION_CORRECTION_SHA256, "authorization correction hash mismatch")
    require(sha256_file(args.packet / "request_manifest.json") == PARENT_MANIFEST_SHA256, "parent manifest hash mismatch")
    packet_checks = verify_checksum_manifest(args.manifest.parent, args.packet_checksums, PACKET_CHECKSUMS_SHA256)

    manifest = read_json(args.manifest)
    require(manifest["experiment_id"] == EXPERIMENT_ID, "experiment ID changed")
    require(manifest["executable"] is True, "manifest not executable")
    require(manifest["request_cap"] == REQUEST_CAP, "request cap changed")
    require(manifest["authorized_scored_requests"] == 0, "manifest authorization field changed")
    require(manifest["conditions"] == list(CONDITIONS), "condition list changed")
    require(manifest["samples"] == 24 and len(manifest["sample_ids"]) == 24, "sample set changed")
    require(len(manifest["requests"]) == REQUEST_CAP, "wrong request count")
    require(len({row["request_id"] for row in manifest["requests"]}) == REQUEST_CAP, "duplicate request IDs")
    require(Counter(row["condition"] for row in manifest["requests"]) == {condition: 24 for condition in CONDITIONS}, "condition balance changed")
    require(sha256_bytes(canonical_bytes(manifest["requests"])) == manifest["rows_sha256"], "row hash changed")
    for row in manifest["requests"]:
        verify_manifest_row(args.packet, row)

    backend = read_json(args.backend_config)
    require(backend["backend_id"] == BACKEND_ID, "backend ID changed")
    require(backend["model_id"] == MODEL_ID, "model ID changed")
    require(backend["revision"] == MODEL_REVISION, "model revision changed")
    require(backend["single_gpu"] is True, "backend is not single-GPU")
    require(backend["visible_device_count"] == 1, "visible device count changed")
    require(backend["device_map"] == {"": 0}, "device map changed")
    require(backend["no_offload"] is True, "offload changed")
    require(backend["no_attention_kernel_change"] is True, "attention implementation changed")
    require(backend["attention_implementation"] == "sdpa", "attention implementation changed")
    require(backend["quantization"]["single_gpu"] is True, "quantization is not single-GPU")
    require(backend["quantization"]["offload"] is None, "quantization offload changed")
    require(backend["runtime"]["transformers"] == "4.57.6", "transformers version changed")
    require(backend["runtime"]["bitsandbytes"] == "0.50.2", "bitsandbytes version changed")
    require(backend["runtime"]["accelerate"] == "1.10.1", "accelerate version changed")

    gate = read_json(args.technical_gate)
    require(gate["experiment_id"] == EXPERIMENT_ID, "technical gate experiment changed")
    require(gate["status"] == "FEASIBLE" and gate["technical_gate_passed"] is True, "technical gate not passed")
    require(gate["single_gpu"] is True, "technical gate is not single-GPU")
    require(gate["attempts_started"] == 2 and gate["attempts_succeeded"] == 2, "technical gate attempt count changed")
    require(gate["scored_requests"] == 0 and gate["reference_answers_read"] is False, "technical gate scored a request")

    authorization = read_json(args.authorization)
    require(authorization["experiment_id"] == EXPERIMENT_ID, "authorization experiment changed")
    require(authorization["authorized_requests"] == REQUEST_CAP, "authorization request count changed")
    require(authorization["maximum_generation_attempts"] == REQUEST_CAP, "authorization attempt cap changed")
    require(authorization["automatic_retries"] == 0, "authorization allows retries")
    require(authorization["allocated_devices"] == 1, "authorization is not single-GPU")
    require(authorization["scientific_gpu_budget_device_seconds"] == GPU_BUDGET_DEVICE_SECONDS, "authorization GPU budget changed")
    require(authorization["frozen_hashes"]["request_manifest_sha256"] == MANIFEST_SHA256, "authorization manifest hash changed")
    require(authorization["frozen_hashes"]["backend_config_sha256"] == BACKEND_CONFIG_SHA256, "authorization backend hash changed")
    require(authorization["frozen_hashes"]["technical_gate_sha256"] == TECHNICAL_GATE_SHA256, "authorization gate hash changed")
    require(authorization["frozen_hashes"]["packet_checksums_sha256"] == SUPPLIED_PACKET_CHECKSUMS_SHA256, "authorization packet hash field changed")
    correction = read_json(args.authorization_correction)
    require(correction["experiment_id"] == EXPERIMENT_ID, "authorization correction experiment changed")
    require(correction["original_authorization_sha256"] == AUTHORIZATION_SHA256, "authorization correction binds wrong record")
    require(correction["supplied_packet_checksums_sha256"] == SUPPLIED_PACKET_CHECKSUMS_SHA256, "authorization correction supplied hash changed")
    require(correction["actual_frozen_packet_checksums_sha256"] == PACKET_CHECKSUMS_SHA256, "authorization correction actual hash changed")
    require(correction["supplied_length"] == 63 and correction["actual_length"] == 64, "authorization correction length changed")
    require(correction["frozen_packet_bytes_modified"] is False, "authorization correction reports packet modification")
    require(correction["authorization_record_rewritten"] is False, "authorization record was rewritten")
    require(correction["request_manifest_rewritten"] is False, "request manifest was rewritten")
    require(correction["frozen_packet_files_verified"] == 21, "authorization correction file count changed")
    require(correction["all_other_authorized_hashes_verified"] is True, "authorization correction lacks hash verification")
    require(correction["authorized_requests"] == REQUEST_CAP and correction["automatic_retries"] == 0, "authorization correction budget changed")

    audit = read_json(args.audit)
    require(audit["experiment_id"] == EXPERIMENT_ID, "audit experiment changed")
    require(len(audit["records"]) == REQUEST_CAP, "audit request count changed")
    audit_by_id = {row["request_id"]: row for row in audit["records"]}
    require(set(audit_by_id) == {row["request_id"] for row in manifest["requests"]}, "audit request IDs changed")
    for row in manifest["requests"]:
        expected = audit_by_id[row["request_id"]]
        require(expected["payload_sha256"] == row["payload_sha256"], "audit payload changed")
        require(expected["prompt_sha256"] == row["prompt_sha256"], "audit prompt changed")
        require(expected["image_count"] == EXPECTED_IMAGES[row["condition"]], "audit image count changed")

    return {
        "manifest": manifest,
        "backend": backend,
        "gate": gate,
        "authorization": authorization,
        "authorization_correction": correction,
        "audit_by_id": audit_by_id,
        "packet_checks": packet_checks,
        "hashes": {
            "request_manifest_sha256": MANIFEST_SHA256,
            "backend_config_sha256": BACKEND_CONFIG_SHA256,
            "technical_gate_sha256": TECHNICAL_GATE_SHA256,
            "packet_checksums_sha256": PACKET_CHECKSUMS_SHA256,
            "authorization_sha256": AUTHORIZATION_SHA256,
            "authorization_correction_sha256": AUTHORIZATION_CORRECTION_SHA256,
            "audit_sha256": AUDIT_SHA256,
            "parent_manifest_sha256": PARENT_MANIFEST_SHA256,
        },
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "request_id", "sample_id", "condition", "valid", "label", "parse_mode",
        "strict_format", "input_tokens", "output_tokens", "visual_tokens",
        "text_tokens", "latency_ms", "gpu_time_s", "peak_allocated_bytes",
        "peak_reserved_bytes", "raw_text",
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


def persist_outputs(out: Path, summary: dict, responses: list[dict], attempts: list[dict]) -> None:
    write_json(out / "run_summary.json", summary)
    write_json(out / "predictions.json", responses)
    write_json(out / "responses_by_sample.json", {
        sample: [row for row in responses if row["sample_id"] == sample]
        for sample in sorted({row["sample_id"] for row in responses})
    })
    write_csv(out / "predictions.csv", responses)
    checksums(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--backend-config", type=Path, required=True)
    parser.add_argument("--technical-gate", type=Path, required=True)
    parser.add_argument("--packet-checksums", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--authorization-correction", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("responses.jsonl", "attempts.jsonl", "attempt_results.jsonl"):
        path = out / name
        require(not path.exists() or path.stat().st_size == 0, f"refusing to append to existing {name}")
    started_at = utc_now()
    started = time.perf_counter()
    summary = {
        "schema_version": "blink-sc-compact-cue-scientific-run-v1",
        "experiment_id": EXPERIMENT_ID,
        "run_id": "run1",
        "status": "STARTING",
        "started_at": started_at,
        "request_cap": REQUEST_CAP,
        "condition_counts": {"R0": 24, "R1": 24, "R3": 24},
        "automatic_retries": 0,
        "allocated_devices": 1,
        "gpu_budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
        "wall_cap_seconds": WALL_CAP_SECONDS,
        "scored_requests": 0,
        "reference_answers_read": False,
        "evaluator_read": False,
        "dift_rerun": False,
    }
    write_json(out / "run_summary.json", summary)

    try:
        frozen = verify_frozen(args)
        manifest = frozen["manifest"]
        audit_by_id = frozen["audit_by_id"]
        verification = {
            "verified_at_utc": utc_now(),
            "frozen_hashes": frozen["hashes"],
            "packet_checks": frozen["packet_checks"],
            "request_count": len(manifest["requests"]),
            "condition_counts": dict(Counter(row["condition"] for row in manifest["requests"])),
            "manifest_rows_sha256": manifest["rows_sha256"],
            "authorization": frozen["authorization"],
            "authorization_correction": frozen["authorization_correction"],
            "synthetic_attempts_in_preflight": 2,
            "scored_requests_before_run": 0,
        }
        write_json(out / "verification.json", verification)
        summary.update({"status": "PREFLIGHTED", "verification": verification["frozen_hashes"]})
        write_json(out / "run_summary.json", summary)
        shutil.copy2(args.authorization, out / "AUTHORIZATION.json")
        shutil.copy2(args.authorization_correction, out / "AUTHORIZATION_CORRECTION.json")
        if args.verify_only:
            summary.update({"status": "VERIFIED_ONLY", "finished_at": utc_now(), "wall_seconds": time.perf_counter() - started})
            write_json(out / "run_summary.json", summary)
            return 0

        require(args.model_path is not None, "model path is required for execution")
        require(args.model_path.is_dir(), "model path is missing")
        import torch
        require(torch.cuda.is_available(), "CUDA unavailable")
        require(torch.cuda.device_count() == 1, f"expected one CUDA device, got {torch.cuda.device_count()}")
        require("T4" in torch.cuda.get_device_name(0), f"expected T4, got {torch.cuda.get_device_name(0)}")

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        backend = FrozenQwenNF4Backend("7b", args.model_path)
        load_started = time.perf_counter()
        backend.load()
        load_seconds = time.perf_counter() - load_started
        require(backend.revision == MODEL_REVISION, "loaded revision changed")
        require(backend.backend_id == BACKEND_ID, "loaded backend changed")
        base = memory_stats(torch)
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
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "bitsandbytes": __import__("bitsandbytes").__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            "visible_cuda_devices": int(torch.cuda.device_count()),
        }
        summary["memory_after_load"] = base
        summary["status"] = "EXECUTING"
        write_json(out / "run_summary.json", summary)

        processor = backend._processor
        merge_size = int(getattr(processor.image_processor, "merge_size", 2))
        responses = []
        attempts = []
        by_condition = defaultdict(list)
        global_peak_alloc = base["peak_allocated_bytes"]
        global_peak_reserved = base["peak_reserved_bytes"]
        active_gpu_seconds = 0.0
        min_free = base["free_bytes"]
        min_headroom = base["peak_headroom_bytes"]
        attempts_path = out / "attempts.jsonl"
        attempt_results_path = out / "attempt_results.jsonl"
        responses_path = out / "responses.jsonl"
        responses_path.write_text("", encoding="utf-8")

        for index, row in enumerate(manifest["requests"], start=1):
            elapsed = time.perf_counter() - started
            require(elapsed < WALL_CAP_SECONDS, f"wall cap reached before request {index}")
            require(index <= REQUEST_CAP, f"attempt cap reached at request {index}")
            images = load_images(args.packet, row)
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
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = memory_stats(torch)
            attempt = {
                "attempt_index": index,
                "request_id": row["request_id"],
                "sample_id": row["sample_id"],
                "condition": row["condition"],
                "payload_sha256": row["payload_sha256"],
                "started_at": utc_now(),
                "status": "STARTED",
                "synthetic": False,
                "scored": True,
                "automatic_retry": False,
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "backend_id": BACKEND_ID,
                "max_new_tokens": 8,
                "memory_before": before,
            }
            append_jsonl(attempts_path, attempt)
            attempts.append(attempt)
            response = None
            try:
                call_started = time.perf_counter()
                response = backend.generate(request)
                call_seconds = time.perf_counter() - call_started
                after = memory_stats(torch)
                metadata = dict(backend.last_metadata)
                expected = audit_by_id[row["request_id"]]
                expected_images = EXPECTED_IMAGES[row["condition"]]
                grid = metadata.get("image_grid_thw")
                if expected_images == 0:
                    require(metadata.get("vision_tensor_sha256") is None, f"{row['request_id']} unexpectedly received pixels")
                    require(grid is None, f"{row['request_id']} unexpectedly received an image grid")
                    visual_tokens = 0
                else:
                    require(metadata.get("vision_tensor_sha256") is not None, f"{row['request_id']} received no vision tensor")
                    require(metadata.get("vision_tensor_shape"), f"{row['request_id']} has no vision tensor shape")
                    require(isinstance(grid, list) and len(grid) == expected_images, f"{row['request_id']} image grid count mismatch: {grid!r}")
                    require(grid == expected["image_grid_thw"], f"{row['request_id']} image grid changed")
                    visual_tokens = sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid)
                input_tokens = int(response.input_tokens)
                output_tokens = int(response.output_tokens)
                require(1 <= output_tokens <= 8, f"{row['request_id']} output token count invalid")
                require(input_tokens == expected["total_sequence_tokens"], f"{row['request_id']} input token count changed")
                require(visual_tokens == expected["visual_tokens"], f"{row['request_id']} visual token count changed")
                require(input_tokens - visual_tokens == expected["text_tokens"], f"{row['request_id']} text token count changed")
                require(after["free_bytes"] >= MIN_FREE_AFTER_BYTES, f"{row['request_id']} free VRAM below floor")
                require(after["peak_headroom_bytes"] >= MIN_PEAK_HEADROOM_BYTES, f"{row['request_id']} allocated headroom below floor")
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
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "visual_tokens": int(visual_tokens),
                    "text_tokens": int(input_tokens - visual_tokens),
                    "latency_ms": float(call_seconds * 1000.0),
                    "gpu_time_s": float(metadata.get("gpu_time_s") or 0.0),
                    "vision_tensor_sha256": metadata.get("vision_tensor_sha256"),
                    "vision_tensor_shape": metadata.get("vision_tensor_shape"),
                    "image_grid_thw": grid,
                    "image_seen": bool(metadata.get("image_seen")),
                    "peak_allocated_bytes": int(after["peak_allocated_bytes"]),
                    "peak_reserved_bytes": int(after["peak_reserved_bytes"]),
                    "memory_before": before,
                    "memory_after": after,
                    "executed": True,
                }
                with responses_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                append_jsonl(attempt_results_path, {
                    "attempt_index": index,
                    "request_id": row["request_id"],
                    "status": "COMPLETED",
                    "finished_at": utc_now(),
                    "latency_ms": record["latency_ms"],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "raw_text_sha256": sha256_text(response.text),
                    "raw_text_persisted": True,
                })
                responses.append(record)
                by_condition[row["condition"]].append(record)
                global_peak_alloc = max(global_peak_alloc, record["peak_allocated_bytes"])
                global_peak_reserved = max(global_peak_reserved, record["peak_reserved_bytes"])
                active_gpu_seconds += record["gpu_time_s"]
                min_free = min(min_free, after["free_bytes"])
                min_headroom = min(min_headroom, after["peak_headroom_bytes"])
                print(json.dumps({"index": index, "request_id": row["request_id"], "valid": parsed["valid"], "label": parsed["label"]}, sort_keys=True), flush=True)
            except Exception as exc:
                failure = {
                    "attempt_index": index,
                    "request_id": row["request_id"],
                    "status": "FAILED",
                    "finished_at": utc_now(),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                if response is not None:
                    failure["raw_text"] = response.text
                    failure["raw_text_sha256"] = sha256_text(response.text)
                    failure["output_tokens"] = int(response.output_tokens)
                append_jsonl(attempt_results_path, failure)
                raise
            finally:
                del response, request, images
                gc.collect()
                torch.cuda.empty_cache()
            summary["attempts_started"] = len(attempts)
            summary["completed"] = len(responses)
            write_json(out / "run_summary.json", summary)

        require(len(attempts) == REQUEST_CAP, "attempt count mismatch")
        require(len(responses) == REQUEST_CAP, "response count mismatch")
        elapsed = time.perf_counter() - started
        require(elapsed <= GPU_BUDGET_DEVICE_SECONDS, "GPU budget exceeded")
        summary.update({
            "status": "COMPLETE",
            "finished_at": utc_now(),
            "wall_seconds": elapsed,
            "attempts_started": len(attempts),
            "attempts_completed": len(responses),
            "attempts_failed": len(attempts) - len(responses),
            "completed": len(responses),
            "scored_requests": len(responses),
            "remaining": REQUEST_CAP - len(responses),
            "valid": sum(row["parsed"]["valid"] for row in responses),
            "invalid": sum(not row["parsed"]["valid"] for row in responses),
            "by_condition": {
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
            },
            "answer_distribution": {
                condition: dict(Counter(row["parsed"]["label"] for row in by_condition[condition]))
                for condition in CONDITIONS
            },
            "accounting": {
                "authorized_requests": REQUEST_CAP,
                "attempted_requests": len(attempts),
                "completed_requests": len(responses),
                "automatic_retries": 0,
                "executed_once": True,
                "allocated_devices": 1,
                "wall_seconds": elapsed,
                "allocated_device_seconds": elapsed,
                "allocated_device_hours": elapsed / 3600.0,
                "gpu_active_seconds": active_gpu_seconds,
                "model_load_seconds": load_seconds,
                "peak_allocated_bytes": global_peak_alloc,
                "peak_reserved_bytes": global_peak_reserved,
                "min_free_after_bytes": min_free,
                "min_peak_headroom_bytes": min_headroom,
                "budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
                "within_budget": elapsed <= GPU_BUDGET_DEVICE_SECONDS,
                "scored_requests": len(responses),
            },
        })
        write_json(out / "kernel_usage.json", {
            "started_at": started_at,
            "finished_at": summary["finished_at"],
            "wall_seconds": elapsed,
            "allocated_devices": 1,
            "allocated_device_seconds": elapsed,
            "allocated_device_hours": elapsed / 3600.0,
            "gpu_active_seconds": active_gpu_seconds,
            "model_load_seconds": load_seconds,
            "peak_allocated_bytes": global_peak_alloc,
            "peak_reserved_bytes": global_peak_reserved,
            "min_free_after_bytes": min_free,
            "min_peak_headroom_bytes": min_headroom,
            "budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
            "within_budget": elapsed <= GPU_BUDGET_DEVICE_SECONDS,
        })
        persist_outputs(out, summary, responses, attempts)
        return 0
    except Exception as exc:
        elapsed = time.perf_counter() - started
        summary["status"] = "TECHNICAL_FAILURE"
        summary["stop_reason"] = f"{type(exc).__name__}: {exc}"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        summary["finished_at"] = utc_now()
        summary["wall_seconds"] = elapsed
        summary["attempts_started"] = len(locals().get("attempts", []))
        summary["completed"] = len(locals().get("responses", []))
        summary["remaining"] = REQUEST_CAP - summary["completed"]
        summary["accounting"] = {
            "authorized_requests": REQUEST_CAP,
            "attempted_requests": summary["attempts_started"],
            "completed_requests": summary["completed"],
            "automatic_retries": 0,
            "allocated_devices": 1,
            "wall_seconds": elapsed,
            "allocated_device_seconds": elapsed,
            "allocated_device_hours": elapsed / 3600.0,
            "budget_device_seconds": GPU_BUDGET_DEVICE_SECONDS,
            "within_budget": elapsed <= GPU_BUDGET_DEVICE_SECONDS,
            "scored_requests": summary["completed"],
        }
        write_json(out / "run_summary.json", summary)
        checksums(out)
        print(json.dumps({"status": summary["status"], "error": summary["error"]}, sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
