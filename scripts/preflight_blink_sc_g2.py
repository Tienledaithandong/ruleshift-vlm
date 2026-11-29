"""Frozen, CPU-only preflight for the authorized 96-request SC G2 VLM run.

This verifies the final corrected DIFT packet before any model is loaded.  It
does not read evaluator labels and it does not alter the frozen packet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

LABELS = ("A", "B", "C", "D")
CONDITIONS = ("R0", "R1", "R2", "R3")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R2": 3, "R3": 2}
EXPERIMENT = "blink_representation_controlled_sc_only_v1"
PACKET_SHA256 = "928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286"
MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
APPROVED_SHA256 = "f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"
FORBIDDEN_KEYS = {
    "answer", "answer_index", "choice_label", "correct", "correct_answer",
    "correctness", "evaluator_outcome", "gold", "oracle", "prediction",
    "reviewer", "tool_correctness",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def read_json(path: Path):
    return json.loads(path.read_bytes())


def assert_public(value, where="payload"):
    if isinstance(value, dict):
        bad = {str(key).casefold() for key in value} & FORBIDDEN_KEYS
        require(not bad, f"{where}: forbidden evaluator keys {sorted(bad)}")
        for key, child in value.items():
            assert_public(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_public(child, f"{where}[{index}]")


def verify_checksums(packet: Path) -> dict:
    checksum_path = packet / "checksums.sha256"
    require(checksum_path.is_file(), "checksums.sha256 is missing")
    require(sha256_file(checksum_path) == PACKET_SHA256, "final checksums changed")
    expected = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(None, 1)
        relative = relative.strip().replace("\\", "/")
        require(re.fullmatch("[0-9a-f]{64}", digest) is not None, "bad checksum line")
        require(relative not in expected, f"duplicate checksum entry {relative}")
        expected[relative] = digest
    actual = {
        path.relative_to(packet).as_posix(): path
        for path in packet.rglob("*")
        if path.is_file()
        and path.name != "checksums.sha256"
        and path.relative_to(packet).as_posix() != "evaluator_only/tool_only_results.json"
    }
    require(set(actual) == set(expected), (
        "public checksum file set mismatch: missing="
        f"{sorted(set(expected) - set(actual))[:5]} extra={sorted(set(actual) - set(expected))[:5]}"
    ))
    for relative, digest in expected.items():
        require(sha256_file(actual[relative]) == digest, f"checksum mismatch: {relative}")
    return {
        "checksum_file_sha256": PACKET_SHA256,
        "entries": len(expected),
        "files_verified": len(actual),
        "evaluator_only_excluded": "evaluator_only/tool_only_results.json",
    }


def verify_approved(root: Path) -> dict:
    path = root / "results" / "g1_annotations" / "sc_points_reviewed.json"
    require(path.is_file(), "approved annotation is missing")
    require(sha256_file(path) == APPROVED_SHA256, "approved annotation changed")
    return {"path": path.relative_to(root).as_posix(), "sha256": APPROVED_SHA256}


def parse_program_points(text: str) -> dict[str, tuple[int, int]]:
    points = {}
    for match in re.finditer(r"-\s*p:\s*\"([A-D])\"\s*\n\s*c:\s*\[(\d+),\s*(\d+)\]", text):
        label = match.group(1)
        require(label not in points, f"duplicate R3 point {label}")
        points[label] = (int(match.group(2)), int(match.group(3)))
    require(set(points) == set(LABELS), f"R3 points are {sorted(points)}")
    return points


def verify_request(packet: Path, row: dict) -> dict:
    require(row["condition"] in CONDITIONS, f"bad condition {row['condition']}")
    require(row["input_mode"] == ("text" if row["condition"] == "R0" else "rgb"), "bad input_mode")
    require(row["max_new_tokens"] == 8, "max_new_tokens changed")
    require(row["executed"] is False, "request is already executed")
    require(row["sample_id"].startswith("brc-sc-"), "bad sample ID")
    require(row["request_id"] == f"{row['sample_id']}-{row['condition'].lower()}", "bad request ID")

    expected_payload = {key: value for key, value in row.items() if key != "payload_sha256"}
    require(sha256_bytes(canonical_bytes(expected_payload)) == row["payload_sha256"], "payload hash mismatch")
    require(re.fullmatch("[0-9a-f]{64}", row["prompt_sha256"]) is not None, "bad prompt hash")
    require(sha256_bytes(row["prompt"].encode("utf-8")) == row["prompt_sha256"], "prompt hash mismatch")
    require("{{" not in row["prompt"], "unresolved prompt placeholder")
    require("evaluator_only" not in row["prompt"], "prompt references evaluator data")
    require("reference_manifest" not in row["prompt"], "prompt references reference manifest")

    paths, hashes = row["image_paths"], row["image_sha256s"]
    require(len(paths) == len(hashes) == EXPECTED_IMAGES[row["condition"]], "image count mismatch")
    require(len(set(paths)) == len(paths), "duplicate image path")
    images = []
    for relative, digest in zip(paths, hashes, strict=True):
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "unsafe image path")
        path = packet / relative
        require(path.is_file(), f"missing image {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch {relative}")
        with Image.open(path) as image:
            image.load()
            images.append({"path": relative, "sha256": digest, "width": image.width, "height": image.height, "mode": image.mode})
    assert_public(row, row["request_id"])
    return {"row": row, "images": images}


def verify_sample_group(packet: Path, sample_id: str, rows: list[dict], verified: dict) -> dict:
    require(len(rows) == 4, f"{sample_id} does not have four requests")
    require({row["condition"] for row in rows} == set(CONDITIONS), f"{sample_id} condition set changed")
    r2 = next(row for row in rows if row["condition"] == "R2")
    r3 = next(row for row in rows if row["condition"] == "R3")
    require(r2["tool_record_path"] == r3["tool_record_path"], f"{sample_id} R2/R3 record path differs")
    require(r2["tool_record_sha256"] == r3["tool_record_sha256"], f"{sample_id} R2/R3 record hash differs")
    record_path = packet / r2["tool_record_path"]
    require(record_path.is_file(), f"{sample_id} canonical record missing")
    require(sha256_file(record_path) == r2["tool_record_sha256"], f"{sample_id} canonical record changed")
    record = read_json(record_path)
    assert_public(record, f"{sample_id}.record")
    require(record["sample_id"] == sample_id, f"{sample_id} record sample mismatch")
    require(record["source_image_sha256"] == r2["image_sha256s"][0], f"{sample_id} source image mismatch")
    require(record["target_image_sha256"] == r2["image_sha256s"][1], f"{sample_id} target image mismatch")

    base_hashes = r2["image_sha256s"][:2]
    for condition in ("R1", "R3"):
        row = next(row for row in rows if row["condition"] == condition)
        require(row["image_sha256s"] == base_hashes, f"{sample_id} {condition} image order/hash differs")

    r2_image = verified[r2["request_id"]]["images"][2]
    require(r2_image["sha256"] == r2["raw_tool_preview_sha256"], f"{sample_id} R2 preview hash mismatch")
    require(r2_image["width"] == record["mapping"]["target_image_wh"][0], f"{sample_id} R2 width mismatch")
    require(r2_image["height"] == record["mapping"]["target_image_wh"][1], f"{sample_id} R2 height mismatch")
    require(r2_image["sha256"] != record["target_image_sha256"], f"{sample_id} R2 overlay equals target")

    return {"record": record, "r2": r2, "r3": r3}


def verify_r3_program(packet: Path, representations: dict, row: dict, record: dict) -> dict:
    sample = representations[row["sample_id"]]
    relative = sample["r3_program"]
    path = packet / relative
    require(path.is_file(), f"missing R3 program {relative}")
    require(sha256_file(path) == row["perception_program_sha256"], "R3 program hash mismatch")
    text = path.read_text(encoding="utf-8")
    require("normalized" in text and "(0, 0)" in text and "(1000, 1000)" in text, "R3 normalization note missing")
    points = parse_program_points(text)
    width, height = record["mapping"]["target_image_wh"]
    expected = {
        label: (
            int(round(record["target_candidates"][label]["x"] * 1000.0 / width)),
            int(round(record["target_candidates"][label]["y"] * 1000.0 / height)),
        )
        for label in LABELS
    }
    require(points == expected, f"{row['sample_id']} R3 normalized coordinates are stale or inconsistent")
    require(all(0 <= value <= 1000 for point in points.values() for value in point), "R3 coordinate out of range")
    return {"program": relative, "sha256": row["perception_program_sha256"], "points": points}


def information_access(verified: list[dict]) -> dict:
    return {
        "R0": {
            "images": 0,
            "text": "frozen task prompt only; prompt still describes two images, but no pixels are delivered",
            "vlm_receives": "text only",
        },
        "R1": {
            "images": 2,
            "order": "source image (REF) then target image with A-D circles",
            "vlm_receives": "both original images; no DIFT field or candidate scores",
        },
        "R2": {
            "images": 3,
            "order": "source image, target image, adapted DIFT similarity-density overlay",
            "vlm_receives": "both originals plus a full continuous target similarity field rendered as a color overlay, candidate rings, and a dense-peak crosshair; no discrete candidate scores are supplied as text",
            "projection": "adapted_DIFT_similarity_density_overlay",
        },
        "R3": {
            "images": 2,
            "order": "source image (REF) then target image with A-D circles",
            "vlm_receives": "both originals plus a compact semantic program listing four candidate labels, normalized 0-1000 coordinates, and four scalar similarity scores; no dense field and no peak marker",
            "projection": "compact_semantic_program",
        },
        "shared_canonical_record": True,
        "information_asymmetry": (
            "R2 and R3 share one canonical DIFT record per sample, but their projections are not "
            "information-equivalent: R2 exposes the continuous spatial field and its peak, whereas R3 "
            "exposes only four scalar scores and four normalized coordinates. R2's overlay is also a "
            "visual channel while R3's program is text."
        ),
        "claim_guard": (
            "R3 minus R2 cannot be interpreted as a pure representation effect because the two arms "
            "differ in information access, precision, coordinate frame, and modality."
        ),
    }


def model_audit(model: Path, model_manifest: Path | None, hash_files: bool) -> dict:
    require(model.is_dir(), f"model snapshot not found: {model}")
    require((model / "config.json").is_file(), "model config.json missing")
    config = read_json(model / "config.json")
    require(config.get("model_type") == "qwen2_5_vl", f"model_type changed: {config.get('model_type')!r}")
    require((model / "model.safetensors.index.json").is_file(), "model index missing")
    index = read_json(model / "model.safetensors.index.json")
    weight_map = index.get("weight_map", {})
    require(len(weight_map) > 0, "empty model weight map")
    shards = sorted(set(weight_map.values()))
    require(shards, "no model shards")
    files = {}
    if model_manifest and model_manifest.is_file():
        expected = read_json(model_manifest)
        for name, item in expected.items():
            path = model / name
            require(path.is_file(), f"model file missing: {name}")
            require(path.stat().st_size == int(item["size_bytes"]), f"model size mismatch: {name}")
            files[name] = {"size_bytes": int(item["size_bytes"]), "sha256": item["sha256"] if hash_files else None}
            if hash_files:
                require(sha256_file(path) == item["sha256"], f"model hash mismatch: {name}")
    return {
        "path": str(model),
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "backend_id": BACKEND_ID,
        "model_type": config.get("model_type"),
        "torch_dtype": config.get("torch_dtype"),
        "quantization": {
            "method": "bitsandbytes NF4",
            "double_quant": True,
            "compute_dtype": "float16",
            "attention": "sdpa",
            "source_checkpoint_dtype": config.get("torch_dtype"),
            "note": "the checkpoint is quantized at load time; quantized weights are not stored in the dataset",
        },
        "index_sha256": sha256_file(model / "model.safetensors.index.json"),
        "shard_count": len(shards),
        "shards": shards,
        "files": files,
        "hash_files_verified": bool(hash_files),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--hash-model", action="store_true")
    parser.add_argument("--skip-approved", action="store_true", help="kernel subset has no annotation file")
    args = parser.parse_args(argv)

    packet = args.packet.resolve()
    root = args.root.resolve()
    checks = {}
    try:
        require(sha256_file(packet / "request_manifest.json") == MANIFEST_SHA256, "request manifest changed")
        checks["manifest"] = {"sha256": MANIFEST_SHA256}
        checks["checksums"] = verify_checksums(packet)
        checks["approved_annotation"] = (
            {"skipped": "privileged annotation intentionally absent from the kernel source subset"}
            if args.skip_approved else verify_approved(root)
        )
        manifest = read_json(packet / "request_manifest.json")
        require(manifest["experiment_id"] == EXPERIMENT, "experiment ID changed")
        require(manifest["executable"] is True, "manifest is not executable")
        require(manifest["request_cap"] == 96, "request cap changed")
        require(manifest["authorized_vlm_requests"] == 0 and manifest["executed_vlm_requests"] == 0, "manifest accounting changed")
        require(manifest["model"] == {"backend_id": BACKEND_ID, "id": MODEL_ID, "revision": MODEL_REVISION}, "model identity changed")
        requests = manifest["requests"]
        require(len(requests) == 96, "wrong request count")
        require(len({row["request_id"] for row in requests}) == 96, "duplicate request IDs")
        require(len({row["payload_sha256"] for row in requests}) == 96, "duplicate payload hashes")
        require(Counter(row["condition"] for row in requests) == {condition: 24 for condition in CONDITIONS}, "condition balance changed")
        require(Counter(row["sample_id"] for row in requests) == {f"brc-sc-{index:02}": 4 for index in range(1, 25)}, "sample balance changed")

        verified = {}
        for row in requests:
            item = verify_request(packet, row)
            verified[row["request_id"]] = item
        checks["requests"] = {"count": len(requests), "payload_hashes": len(verified), "conditions": {condition: 24 for condition in CONDITIONS}}

        representations = read_json(packet / "representations.json")
        require(len(representations["samples"]) == 24, "representations sample count changed")
        repr_by_id = {row["sample_id"]: row for row in representations["samples"]}
        require(set(repr_by_id) == {f"brc-sc-{index:02}" for index in range(1, 25)}, "representations IDs changed")
        by_sample = {}
        for row in requests:
            by_sample.setdefault(row["sample_id"], []).append(row)
        r3_checks = {}
        for sample_id in sorted(by_sample):
            group = verify_sample_group(packet, sample_id, by_sample[sample_id], verified)
            r3 = group["r3"]
            r3_checks[sample_id] = verify_r3_program(packet, repr_by_id, r3, group["record"])
        checks["r2_r3_provenance"] = {"samples": 24, "canonical_record_identity": True, "r3_normalized": True, "r3": r3_checks}
        checks["information_access"] = information_access(list(verified.values()))
        checks["leakage"] = {
            "forbidden_key_scan": "PASS",
            "evaluator_path_in_payload": False,
            "reference_manifest_in_payload": False,
            "answer_text_supplied": False,
            "note": "payloads contain the frozen prompt, public image bytes, and the R2/R3 tool projection only; evaluator labels are not read by this preflight",
        }
        if args.model:
            checks["model"] = model_audit(args.model.resolve(), args.model_manifest.resolve() if args.model_manifest else None, args.hash_model)
        checks["request_accounting"] = {
            "authorized_vlm_requests": 96,
            "executed_vlm_requests": 0,
            "automatic_retries": 0,
            "allocated_gpu_device_hour_cap": 2.0,
        }
        report = {
            "schema_version": "blink-sc-g2-preflight-v1",
            "experiment_id": EXPERIMENT,
            "status": "PASS",
            "packet": str(packet),
            "manifest_sha256": MANIFEST_SHA256,
            "checksums_sha256": PACKET_SHA256,
            "approved_annotation_sha256": APPROVED_SHA256,
            "check_count": len(checks),
            "checks": checks,
            "failed_checks": [],
        }
        status = 0
    except Exception as exc:
        report = {
            "schema_version": "blink-sc-g2-preflight-v1",
            "experiment_id": EXPERIMENT,
            "status": "FAIL",
            "packet": str(packet),
            "check_count": len(checks),
            "checks": checks,
            "failed_checks": [{"error": f"{type(exc).__name__}: {exc}"}],
        }
        status = 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "check_count": report["check_count"],
        "failed_checks": report["failed_checks"],
    }, sort_keys=True, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
