"""Verify completed SC DIFT stages and assemble tool evidence and request payloads."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator.blink_representation_controlled import (
    CONDITIONS,
    MAX_NEW_TOKENS,
    MODEL_BACKEND_ID,
    MODEL_ID,
    MODEL_REVISION,
    emit_semantic_pp,
    render_prompt,
    sha256_bytes,
    sha256_file,
    sha256_text,
    write_json,
)

EXPERIMENT = "blink_representation_controlled_sc_only_v1"
PARENT = ROOT / "results" / "blink_representation_controlled_v1"
SC_PACKET = ROOT / "results" / EXPERIMENT
APPROVED = ROOT / "results" / "g1_annotations" / "approved"
APPROVED_JSON = APPROVED / "sc_points_reviewed.json"
APPROVED_HASHES = APPROVED / "sc_approved_input_hashes.json"
PREFLIGHT = APPROVED / "sc_preflight.json"
STAGED = ROOT / "kaggle_stage" / "blink_sc_dift"
LABELS = ("A", "B", "C", "D")
SAMPLE_IDS = tuple(f"brc-sc-{index:02}" for index in range(1, 25))
GPU_CAP_S = 7200
PHASE_TIMEOUT_S = {"smoke": 1200, "remaining": 2400}
REFERENCE_SHA256 = "f6380b95fbcb14575962a9b0c3d659f34ff91efb0afaaca2ac2223fea60a42c4"
RECORD_SETTINGS = {
    "commit": "9421eb2034396c5b66f1aff37f03e540c264e52f",
    "source_sha256": "ab3c2caac1e61d51d0bdbf1e9c14af7d00f1717d4bd4467ec5cf7decc5933e5e",
    "checkpoint_id": "nlightcho/stable-diffusion-2-1",
    "checkpoint_revision": "68d62ebd0e6d2cb9792299c284651a4b7c29f56e",
    "t": 261,
    "up_ft_index": 1,
    "ensemble_size": 8,
    "prompt": "",
    "resize_wh": [768, 768],
    "resize_interpolation": "bicubic",
    "normalization": "(x / 255 - 0.5) * 2",
    "ensemble_execution": "eight_seeded_single_member_upstream_forwards_mean_float32",
    "attention_backend": "torch_scaled_dot_product_attention",
}
WEIGHT_SHA256 = {
    "unet/diffusion_pytorch_model.safetensors": "1238522277c48923ff2751e238f2742c562e45643f3d50cc93d163cb30638b0c",
    "text_encoder/model.safetensors": "cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c",
    "vae/diffusion_pytorch_model.safetensors": "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
}
FORBIDDEN_KEYS = {
    "answer",
    "answer_index",
    "choice_label",
    "correct",
    "correct_answer",
    "correctness",
    "evaluator_outcome",
    "gold",
    "oracle",
    "prediction",
    "reviewer",
    "tool_correctness",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def canonical_bytes(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def assert_public(value):
    if isinstance(value, dict):
        require(
            not ({key.casefold() for key in value} & FORBIDDEN_KEYS),
            "Evaluator or reviewer data in a public payload",
        )
        for child in value.values():
            assert_public(child)
    elif isinstance(value, list):
        for child in value:
            assert_public(child)


def index_samples(rows):
    by_id = {row["sample_id"]: row for row in rows}
    require(
        len(by_id) == len(rows) and set(by_id) == set(SAMPLE_IDS),
        "Incorrect SC sample coverage",
    )
    return by_id


def frozen_inputs():
    freeze = read_json(APPROVED_HASHES)
    preflight = read_json(PREFLIGHT)
    annotation_sha = sha256_file(APPROVED_JSON)
    require(
        freeze["experiment_id"] == EXPERIMENT
        and freeze["annotation_sha256"]
        == preflight["annotation_sha256"]
        == annotation_sha
        and preflight["status"] == "PASS"
        and preflight["checks_passed"]
        == preflight["checks_total"]
        == len(preflight["checks"])
        == 322
        and all(check["ok"] is True for check in preflight["checks"]),
        "The original 322-check SC preflight must pass for this approved JSON",
    )
    inputs = (
        (PARENT / "public_manifest.json", "frozen_public_manifest_sha256"),
        (SC_PACKET / "sample_manifest.json", "frozen_sc_scope_manifest_sha256"),
        (SC_PACKET / "request_plan_position_only.json", "frozen_position_plan_sha256"),
    )
    for path, key in inputs:
        require(sha256_file(path) == freeze[key], f"Frozen input changed: {path.name}")
    parent_public = read_json(inputs[0][0])
    public = index_samples(read_json(inputs[1][0])["samples"])
    approved = index_samples(read_json(APPROVED_JSON)["samples"])
    parent_rows = index_samples(
        [
            row
            for row in parent_public["samples"]
            if row["task"] == "Semantic_Correspondence"
        ],
    )
    require(
        public == parent_rows, "Frozen SC scope does not match the parent public rows"
    )
    expected_images = {}
    for sample_id, sample in public.items():
        assert_public(sample)
        annotation = approved[sample_id]
        for ix, side in enumerate(("source", "target")):
            relative = Path(sample["image_paths"][ix])
            path = PARENT / relative
            digest = sample["image_sha256s"][ix]
            frozen_relative = path.relative_to(ROOT).as_posix()
            expected_images[frozen_relative] = digest
            with Image.open(path) as image:
                dimensions = list(image.size)
            require(
                Path(annotation[f"{side}_image"]) == Path(frozen_relative)
                and sha256_file(path) == annotation[f"{side}_image_sha256"] == digest
                and dimensions
                == sample["image_sizes"][ix]
                == [annotation[f"{side}_width"], annotation[f"{side}_height"]],
                f"{sample_id} {side} image does not match the approved inputs",
            )
    require(
        freeze["image_sha256s"] == expected_images,
        "Frozen image inventory does not match",
    )
    plan = read_json(inputs[2][0])
    positions = plan["requests"]
    require(
        plan["executable"] is False
        and plan["request_cap"] == len(positions) == 96
        and [(row["sample_id"], row["condition"]) for row in positions]
        == [
            (sample_id, condition)
            for sample_id in SAMPLE_IDS
            for condition in CONDITIONS
        ],
        "The SC request positions are incomplete or out of order",
    )
    return freeze, public, approved, positions


def verify_stage(stage, sample_ids, annotation_sha, phase):
    report = read_json(stage / "resources.json")
    require(
        report["status"] == "PASS"
        and not report["errors"]
        and report["vlm_requests"] == 0
        and report["requested_sample_ids"]
        == report["completed_sample_ids"]
        == list(sample_ids)
        and report["approved_annotation_sha256"] == annotation_sha
        and set(report["sample_resources"]) == set(sample_ids),
        f"{stage} did not pass the DIFT-only stage with the frozen sample IDs",
    )
    for field in (
        "wall_time_s",
        "gpu_wall_time_s",
        "gpu_peak_allocated_bytes",
        "gpu_peak_reserved_bytes",
    ):
        amount = report[field]
        require(
            type(amount) in (float, int) and math.isfinite(amount) and amount > 0,
            f"Invalid {field} in {stage.name}",
        )
    require(
        report["gpu_wall_time_s"] <= report["wall_time_s"],
        f"GPU accounting exceeds wall time in {stage}",
    )
    require(
        report["gpu_peak_allocated_bytes"] <= report["gpu_peak_reserved_bytes"],
        f"Reserved VRAM below allocated VRAM in {stage}",
    )
    require(
        report["kaggle_gpu_runtime"] is True
        and "T4" in report["gpu_name"]
        and type(report["gpu_total_memory_bytes"]) is int
        and report["gpu_peak_reserved_bytes"] <= report["gpu_total_memory_bytes"]
        and report["attention_backend"] == RECORD_SETTINGS["attention_backend"],
        f"Invalid GPU device or peak memory accounting in {stage}",
    )
    require(
        {path.name for path in (stage / "records").iterdir()}
        == {f"{sid}.json" for sid in sample_ids}
        and {path.name for path in (stage / "maps").iterdir()}
        == {f"{sid}.npy" for sid in sample_ids},
        f"Unexpected record or map coverage in {stage}",
    )
    files = {"resources.json"} | {
        f"{folder}/{sid}.{extension}"
        for folder, extension in (("records", "json"), ("maps", "npy"))
        for sid in sample_ids
    }
    checksum_rows = [
        line.split("  ", 1)
        for line in (stage / "checksums.sha256")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    digests = {name: digest for digest, name in checksum_rows}
    require(
        len(checksum_rows) == len(digests)
        and set(digests) == files
        and all(
            sha256_file(stage / name) == digest for name, digest in digests.items()
        ),
        f"DIFT stage artifacts failed checksum validation in {stage}",
    )
    for sid, resources in report["sample_resources"].items():
        require(resources["status"] == "PASS", f"{sid} failed the technical checks")
        for field in (
            "gpu_wall_time_s",
            "source_features_wall_time_s",
            "target_features_wall_time_s",
            "mapping_wall_time_s",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
        ):
            amount = resources[field]
            require(
                type(amount) in (int, float) and math.isfinite(amount) and amount > 0,
                f"{sid} has invalid {field}",
            )
        require(
            resources["gpu_peak_allocated_bytes"]
            <= resources["gpu_peak_reserved_bytes"]
            <= report["gpu_peak_reserved_bytes"],
            f"{sid} has inconsistent peak VRAM",
        )
    kernel = read_json(stage / "kernel_usage.json")
    plan = read_json(STAGED / annotation_sha[:8] / "run_plan.json")
    inventory = kernel["visible_gpu_inventory"]
    require(
        kernel["status"] == "COMPLETE"
        and kernel["phase"] == phase
        and kernel["vlm_requests"] == 0
        and kernel["accelerator"] == "NvidiaTeslaT4"
        and kernel["allocated_gpu_devices"] == 2
        and 1 <= len(inventory) <= 2
        and all("T4" in line for line in inventory)
        and report["gpu_visible_count"] == len(inventory)
        and kernel["sample_ids"] == list(sample_ids)
        and type(kernel["server_timeout_seconds"]) is int
        and 0 < kernel["server_timeout_seconds"] <= PHASE_TIMEOUT_S[phase]
        and plan["phases"][phase]
        == {"sample_ids": list(sample_ids), "timeout_seconds": PHASE_TIMEOUT_S[phase]}
        and plan["approved_annotation_sha256"] == annotation_sha
        and plan["strict_preflight_sha256"] == sha256_file(PREFLIGHT)
        and kernel["geometry_sha256"]
        == plan["geometry_sha256"]
        == report["geometry_sha256"]
        and kernel["runner_sha256"]
        == sha256_file(ROOT / "scripts" / "run_blink_sc_dift_tool.py")
        and kernel["bootstrap_sha256"]
        == sha256_file(ROOT / "scripts" / "bootstrap_blink_sc_dift_kaggle.py")
        and all(
            type(kernel[field]) in (int, float) and math.isfinite(kernel[field])
            for field in ("kernel_wall_seconds", "setup_seconds")
        )
        and 0 <= kernel["setup_seconds"]
        and kernel["setup_seconds"] + report["wall_time_s"]
        <= kernel["kernel_wall_seconds"]
        <= kernel["server_timeout_seconds"],
        f"Invalid Kaggle kernel resource evidence in {stage}",
    )
    report["kernel_usage"] = kernel
    bootstrap_path = stage / "bootstrap_provenance.json"
    provenance = read_json(bootstrap_path)
    runtime = provenance["runtime"]
    require(
        provenance["dift_revision"] == RECORD_SETTINGS["commit"]
        and provenance["dift_source_sha256"] == RECORD_SETTINGS["source_sha256"]
        and provenance["checkpoint_id"] == RECORD_SETTINGS["checkpoint_id"]
        and provenance["checkpoint_revision"] == RECORD_SETTINGS["checkpoint_revision"]
        and all(
            provenance["checkpoint_files"][name]["sha256"] == digest
            for name, digest in WEIGHT_SHA256.items()
        )
        and len(runtime["gpu_devices"]) == report["gpu_visible_count"]
        and runtime["gpu_devices"][0] == report["gpu_name"]
        and runtime["torch_cuda"] == report["cuda_torch_build"]
        and runtime["packages"]["diffusers"] == report["diffusers_version"]
        and len(runtime["empty_prompt_token_ids"]) == 77
        and runtime["empty_prompt_token_ids"][:2] == [49406, 49407]
        and 0 < provenance["bootstrap_wall_seconds"] <= kernel["setup_seconds"],
        f"Pinned DIFT checkpoint or runtime evidence differs in {stage}",
    )
    report["bootstrap_provenance"] = provenance
    report["bootstrap_provenance_sha256"] = sha256_file(bootstrap_path)
    return report


def feature_xy(point, wh, chw):
    feature_wh = (chw[2], chw[1])
    return [
        min(size - 1, max(0, (point[axis] + 0.5) * size / pixels - 0.5))
        for axis, size, pixels in zip(("x", "y"), feature_wh, wh, strict=True)
    ]


def verify_mapping(sid, record, annotation):
    feature = record["feature"]
    mapping = record["mapping"]
    dimensions = {
        side: [annotation[f"{side}_width"], annotation[f"{side}_height"]]
        for side in ("source", "target")
    }
    delta = mapping["max_candidate_density_delta"]
    require(
        mapping["algorithm"] == "bilinear_align_corners_false_border_then_cosine"
        and all(mapping[f"{side}_image_wh"] == wh for side, wh in dimensions.items())
        and type(delta) in (int, float)
        and 0 <= delta <= 2e-5
        and mapping["source_ref_feature_xy"]
        == feature_xy(
            annotation["source_ref"],
            dimensions["source"],
            feature["source_chw"],
        )
        and mapping["target_candidates_feature_xy"]
        == {
            label: feature_xy(point, dimensions["target"], feature["target_chw"])
            for label, point in annotation["target_candidates"].items()
        },
        f"{sid} original-image to feature coordinate mapping differs",
    )


def verify_record(stage, sid, annotation, annotation_sha):
    record_path = stage / "records" / f"{sid}.json"
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    assert_public(record)
    require(
        record_bytes == canonical_bytes(record), f"{sid} is not canonically serialized"
    )
    require(
        record["sample_id"] == sid
        and record["approved_annotation_sha256"] == annotation_sha
        and record["coordinate_convention"] == "original_image_pixels"
        and all(
            record[key] == annotation[key]
            for key in (
                "source_image_sha256",
                "target_image_sha256",
                "source_ref",
                "target_candidates",
            )
        ),
        f"{sid} record differs from approved geometry or images",
    )
    settings = record["dift"]
    expected_seeds = {
        side: [
            int(
                sha256_text(
                    f"ruleshift-blink-sc-dift-g1:{annotation_sha}:{sid}:{side}:{member}"
                )[:8],
                16,
            )
            & 0x7FFFFFFF
            for member in range(8)
        ]
        for side in ("source", "target")
    }
    require(
        all(settings.get(key) == value for key, value in RECORD_SETTINGS.items())
        and settings.get("seeds") == expected_seeds,
        f"{sid} has incomplete or changed DIFT settings",
    )
    feature = record["feature"]
    require(
        type(feature["dim"]) is int
        and feature["dim"] > 0
        and feature["dtype"] == "little_endian_float32"
        and all(
            len(shape) == 3
            and shape[0] == feature["dim"]
            and all(type(axis) is int and axis > 0 for axis in shape)
            for shape in (feature["source_chw"], feature["target_chw"])
        )
        and is_sha256(feature["source_vector_sha256"])
        and is_sha256(feature["target_map_sha256"]),
        f"{sid} feature dimensions or hashes are invalid",
    )
    verify_mapping(sid, record, annotation)
    map_path = stage / "maps" / f"{sid}.npy"
    require(
        sha256_file(map_path) == record["target_similarity_map_sha256"],
        f"{sid} similarity map changed",
    )
    similarity = np.load(map_path, allow_pickle=False)
    require(
        similarity.dtype == np.dtype("float32")
        and similarity.shape
        == (annotation["target_height"], annotation["target_width"])
        and bool(np.isfinite(similarity).all())
        and float(similarity.max()) <= 1.000001
        and float(similarity.min()) >= -1.000001,
        f"{sid} similarity map has invalid dimensions or cosine values",
    )
    scores = record["scores"]
    require(set(scores) == set(LABELS), f"{sid} lacks a complete A–D score set")
    for label in LABELS:
        score = scores[label]
        point = annotation["target_candidates"][label]
        require(
            type(score) in (int, float)
            and math.isfinite(score)
            and abs(score) <= 1.000001
            and math.isclose(
                score,
                float(similarity[point["y"], point["x"]]),
                rel_tol=0,
                abs_tol=1e-7,
            ),
            f"{sid} score {label} does not match the native map at its approved pixel",
        )
    return record, sha256_bytes(record_bytes)


def render_overlay(target_path, similarity, coords, out):
    low, high = float(similarity.min()), float(similarity.max())
    scaled = (
        (similarity - low) / (high - low) if high > low else np.zeros_like(similarity)
    )
    rgb = colormaps["viridis"](scaled, bytes=True)[..., :3]
    with Image.open(target_path) as target:
        canvas = Image.blend(target.convert("RGB"), Image.fromarray(rgb), 0.45)
    draw = ImageDraw.Draw(canvas)
    for label in LABELS:
        x, y = coords[label]["x"], coords[label]["y"]
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), outline=(255, 255, 255), width=2)
    y, x = (
        int(value) for value in np.unravel_index(similarity.argmax(), similarity.shape)
    )
    for width, color in ((5, (0, 0, 0)), (2, (255, 255, 0))):
        draw.line((x - 10, y, x + 10, y), fill=color, width=width)
        draw.line((x, y - 10, x, y + 10), fill=color, width=width)
    canvas.save(out, format="PNG")
    return {"x": x, "y": y}


def build_payload(out, position, sample, representation):
    sid, condition = position["sample_id"], position["condition"]
    require(
        position["request_id"] == f"{sid}-{condition.lower()}"
        and position["max_new_tokens"] == MAX_NEW_TOKENS,
        f"Frozen request changed: {sid} {condition}",
    )
    program = (
        (out / representation["r3_program"]).read_text(encoding="utf-8")
        if condition == "R3"
        else None
    )
    image_paths = list(sample["image_paths"]) if condition != "R0" else []
    if condition == "R2":
        image_paths.append(representation["r2_image"])
    prompt = render_prompt(sample, condition, program)
    requires_tool = condition in ("R2", "R3")
    payload = {
        "request_id": position["request_id"],
        "sample_id": sid,
        "source_idx": sample["source_idx"],
        "task": sample["task"],
        "condition": condition,
        "input_mode": position["input_mode"],
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "image_paths": image_paths,
        "image_sha256s": [sha256_file(out / path) for path in image_paths],
        "tool_record_path": representation["canonical_record"]
        if requires_tool
        else None,
        "tool_record_sha256": representation["canonical_record_sha256"]
        if requires_tool
        else None,
        "raw_tool_preview_sha256": representation["r2_image_sha256"]
        if condition == "R2"
        else None,
        "perception_program_sha256": representation["r3_program_sha256"]
        if condition == "R3"
        else None,
        "max_new_tokens": MAX_NEW_TOKENS,
        "executed": False,
    }
    require(
        "{{" not in prompt and all("{{" not in path for path in image_paths),
        f"Unresolved {sid} {condition}",
    )
    require(
        len(image_paths) == {"R0": 0, "R1": 2, "R2": 3, "R3": 2}[condition],
        f"Image count changed for {sid} {condition}",
    )
    assert_public(payload)
    payload["payload_sha256"] = sha256_bytes(canonical_bytes(payload))
    return payload


def write_artifacts(out, stages, verified, public, positions, freeze, prior_caps):
    for name in ("records", "maps", "r2", "r3"):
        (out / name).mkdir()
    representations = {}
    for sid, record, digest, stage in verified:
        sample = public[sid]
        for path, image_sha in zip(
            sample["image_paths"], sample["image_sha256s"], strict=True
        ):
            target = out / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PARENT / path, target)
            require(
                sha256_file(target) == image_sha, f"{sid} image changed during copy"
            )
        record_rel = f"records/{sid}.json"
        map_rel = f"maps/{sid}.npy"
        shutil.copyfile(stage / record_rel, out / record_rel)
        shutil.copyfile(stage / map_rel, out / map_rel)
        require(
            sha256_file(out / record_rel) == digest, f"{sid} record changed during copy"
        )
        require(
            sha256_file(out / map_rel) == record["target_similarity_map_sha256"],
            f"{sid} map changed during copy",
        )
        preview_rel = f"r2/{sid}.png"
        program_rel = f"r3/{sid}.txt"
        candidates = record["target_candidates"]
        dense_peak = render_overlay(
            out / sample["image_paths"][1],
            np.load(out / map_rel, allow_pickle=False),
            candidates,
            out / preview_rel,
        )
        # The official semantic program contracts coordinates in the 0-1000
        # normalized frame. Normalize here so the emitted note is truthful and
        # no candidate coordinate is printed as if it were on a 0-1000 scale
        # while still being an original-image pixel.
        target_w, target_h = record["mapping"]["target_image_wh"]
        require(target_w > 0 and target_h > 0, f"{sid} invalid target image size")
        points = [
            [
                int(round(candidates[label]["x"] * 1000.0 / target_w)),
                int(round(candidates[label]["y"] * 1000.0 / target_h)),
            ]
            for label in LABELS
        ]
        program, _ = emit_semantic_pp(record["scores"], points)
        (out / program_rel).write_bytes(program.encode("utf-8"))
        representations[sid] = {
            "sample_id": sid,
            "canonical_record": record_rel,
            "canonical_record_sha256": digest,
            "target_similarity_map": map_rel,
            "target_similarity_map_sha256": record["target_similarity_map_sha256"],
            "r2_image": preview_rel,
            "r2_image_sha256": sha256_file(out / preview_rel),
            "r2_kind": "adapted_DIFT_similarity_density_overlay",
            "r2_dense_peak_xy": dense_peak,
            "r3_program": program_rel,
            "r3_program_sha256": sha256_file(out / program_rel),
            "r3_coordinate_convention": "normalized_0_1000_by_official_emitter",
        }
    write_json(
        out / "representations.json",
        {"experiment_id": EXPERIMENT, "samples": list(representations.values())},
    )
    requests = [
        build_payload(
            out, row, public[row["sample_id"]], representations[row["sample_id"]]
        )
        for row in positions
    ]
    require(
        len({row["request_id"] for row in requests}) == len(requests) == 96,
        "Duplicate request ID",
    )
    for sid in SAMPLE_IDS:
        pair = [
            row["tool_record_sha256"]
            for row in requests
            if row["sample_id"] == sid and row["condition"] in ("R2", "R3")
        ]
        require(
            pair == [representations[sid]["canonical_record_sha256"]] * 2,
            f"{sid} R2/R3 mismatch",
        )
    manifest = {
        "schema_version": "blink-sc-dift-proposed-executable-requests-v1",
        "experiment_id": EXPERIMENT,
        "executable": True,
        "execution_status": "PENDING_SEPARATE_G2_AUTHORIZATION",
        "authorized_vlm_requests": 0,
        "executed_vlm_requests": 0,
        "request_cap": 96,
        "approved_annotation_sha256": freeze["annotation_sha256"],
        "frozen_position_plan_sha256": freeze["frozen_position_plan_sha256"],
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "backend_id": MODEL_BACKEND_ID,
        },
        "requests": requests,
    }
    assert_public(manifest)
    write_json(out / "request_manifest.json", manifest)
    write_json(
        out / "resource_usage.json",
        {
            "experiment_id": EXPERIMENT,
            "gpu_budget_seconds": GPU_CAP_S,
            "allocated_gpu_device_time_cap_seconds": 2 * sum(prior_caps) + sum(
                report["kernel_usage"]["server_timeout_seconds"]
                * report["kernel_usage"]["allocated_gpu_devices"]
                for report in stages.values()
            ),
            "prior_attempt_server_timeout_caps_seconds": prior_caps,
            "prior_attempt_gpu_device_second_upper_bound": 2 * sum(prior_caps),
            "kaggle_kernel_wall_time_seconds": sum(
                report["kernel_usage"]["kernel_wall_seconds"]
                for report in stages.values()
            ),
            "allocated_gpu_device_time_seconds": sum(
                report["kernel_usage"]["kernel_wall_seconds"]
                * report["kernel_usage"]["allocated_gpu_devices"]
                for report in stages.values()
            ),
            "dift_gpu_wall_time_seconds": sum(
                report["gpu_wall_time_s"] for report in stages.values()
            ),
            "gpu_peak_allocated_bytes": max(
                report["gpu_peak_allocated_bytes"] for report in stages.values()
            ),
            "gpu_peak_reserved_bytes": max(
                report["gpu_peak_reserved_bytes"] for report in stages.values()
            ),
            "vlm_requests": 0,
            "stages": stages,
        },
    )


def evaluate(out, verified, public):
    # The reference is opened only after every public payload has been built and verified.
    reference_path = PARENT / "reference_manifest.json"
    require(
        sha256_file(reference_path) == REFERENCE_SHA256,
        "Frozen evaluator reference changed",
    )
    reference = index_samples(
        [
            row
            for row in read_json(reference_path)["samples"]
            if row["task"] == "Semantic_Correspondence"
        ]
    )
    total = Counter()
    correct = Counter()
    rows = []
    for sid, record, digest, _ in verified:
        scores = record["scores"]
        frozen = reference[sid]
        require(
            frozen["source_idx"] == public[sid]["source_idx"]
            and frozen["choices"] == public[sid]["choices"],
            f"{sid} evaluator reference does not match the frozen sample",
        )
        answer = frozen["answer"].strip("()")
        require(answer in LABELS, f"{sid} invalid evaluator label")
        first, second, *_ = sorted(LABELS, key=lambda label: -scores[label])
        total[answer] += 1
        correct[answer] += first == answer
        rows.append(
            {
                "sample_id": sid,
                "canonical_record_sha256": digest,
                "scores": scores,
                "prediction": first,
                "answer": answer,
                "correct": first == answer,
                "top_second_margin": scores[first] - scores[second],
                "correct_incorrect_margin": scores[answer]
                - max(scores[label] for label in LABELS if label != answer),
                "coordinate_mapping": record["mapping"],
            }
        )
    require(
        all(total[label] == 6 for label in LABELS),
        "Frozen answer-position balance changed",
    )
    n = len(rows)
    k = correct.total()
    chance = 0.25
    failures = [row for row in rows if not row["correct"]]
    correct_rows = [row for row in rows if row["correct"]]
    confusion = {
        answer: {predicted: 0 for predicted in LABELS} for answer in LABELS
    }
    for row in rows:
        confusion[row["answer"]][row["prediction"]] += 1
    mean_margin = lambda subset: (
        sum(row["top_second_margin"] for row in subset) / len(subset)
        if subset
        else None
    )
    write_json(
        out / "evaluator_only" / "tool_only_results.json",
        {
            "experiment_id": EXPERIMENT,
            "visibility": "evaluator_only",
            "scored_samples": n,
            "correct": k,
            "accuracy": k / n,
            "random_expected_accuracy": chance,
            "accuracy_minus_random_expectation": k / n - chance,
            "one_sided_binomial_p_against_random": sum(
                math.comb(n, wins) * chance**wins * (1 - chance) ** (n - wins)
                for wins in range(k, n + 1)
            ),
            "by_answer_position": {
                label: {
                    "correct": correct[label],
                    "samples": total[label],
                    "accuracy": correct[label] / total[label],
                }
                for label in LABELS
            },
            "failure_analysis": {
                "failure_count": len(failures),
                "mean_top_second_margin_correct": mean_margin(correct_rows),
                "mean_top_second_margin_incorrect": mean_margin(failures),
                "top1_confusion_answer_rows_to_prediction_columns": confusion,
                "per_sample_failures": failures,
            },
            "samples": rows,
        },
    )


def validate_stage(stage, phase, freeze, approved):
    sample_ids = SAMPLE_IDS[:4] if phase == "smoke" else SAMPLE_IDS[4:]
    require(phase in PHASE_TIMEOUT_S, f"Unknown DIFT stage: {phase}")
    report = verify_stage(stage, sample_ids, freeze["annotation_sha256"], phase)
    records = []
    for sid in sample_ids:
        record, digest = verify_record(
            stage, sid, approved[sid], freeze["annotation_sha256"]
        )
        records.append((sid, record, digest, stage))
    return report, records


def enforce_budget(wall_time_caps):
    require(
        all(type(cap) is int and cap > 0 for cap in wall_time_caps)
        and 2 * sum(wall_time_caps) <= GPU_CAP_S,
        "Run timeout caps total more than two GPU-device hours",
    )


def finalize(smoke, remaining, out, prior_caps=()):
    require(not out.exists(), f"Output already exists: {out}")
    freeze, public, approved, positions = frozen_inputs()
    stages = {}
    verified = []
    for phase, stage in (("smoke", smoke), ("remaining", remaining)):
        stages[phase], records = validate_stage(stage, phase, freeze, approved)
        verified.extend(records)
    require(
        all(
            stages["smoke"][field] == stages["remaining"][field]
            for field in (
                "gpu_name",
                "torch_version",
                "diffusers_version",
                "cuda_torch_build",
                "attention_backend",
            )
        ),
        "DIFT runtime or accelerator changed between stages",
    )
    enforce_budget([*prior_caps, *(report["kernel_usage"]["server_timeout_seconds"] for report in stages.values())])
    allocation = sum(
        report["kernel_usage"]["kernel_wall_seconds"]
        * report["kernel_usage"]["allocated_gpu_devices"]
        for report in stages.values()
    )
    require(
        allocation + 2 * sum(prior_caps) <= GPU_CAP_S,
        "Combined Kaggle GPU allocation exceeds the two-hour budget",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    write_artifacts(out, stages, verified, public, positions, freeze, list(prior_caps))
    files = sorted(path for path in out.rglob("*") if path.is_file())
    public_checksums = [
        f"{sha256_file(path)}  {path.relative_to(out).as_posix()}\n"
        for path in files
    ]
    (out / "checksums.sha256").write_bytes(
        "".join(public_checksums).encode("utf-8")
    )
    evaluate(out, verified, public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--remaining", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prior-attempt-cap-seconds", type=int, action="append", default=[])
    parser.add_argument("--remaining-timeout-seconds", type=int)
    args = parser.parse_args()
    if args.remaining is None:
        if args.out is not None:
            parser.error("--out requires --remaining")
        freeze, _, approved, _ = frozen_inputs()
        report, records = validate_stage(
            args.smoke.resolve(), "smoke", freeze, approved
        )
        sample_times = [
            row["gpu_wall_time_s"] for row in report["sample_resources"].values()
        ]
        max_time = max(sample_times)
        kernel = report["kernel_usage"]
        remaining_timeout = (
            PHASE_TIMEOUT_S["remaining"] if args.remaining_timeout_seconds is None
            else args.remaining_timeout_seconds
        )
        require(0 < remaining_timeout <= PHASE_TIMEOUT_S["remaining"], "Invalid remaining-stage timeout")
        time_caps = [*args.prior_attempt_cap_seconds, kernel["server_timeout_seconds"], remaining_timeout]
        enforce_budget(time_caps)
        fixed_time = kernel["kernel_wall_seconds"] - sum(sample_times)
        require(
            fixed_time >= kernel["setup_seconds"],
            "Measured sample times exceed the kernel wall time",
        )
        projected_remaining = (
            fixed_time + (len(SAMPLE_IDS) - len(records)) * max_time + 30
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "technical_only": True,
                    "verified_records": len(records),
                    "maximum_sample_gpu_wall_time_s": max_time,
                    "kernel_setup_and_non_sample_wall_seconds": fixed_time,
                    "projected_remaining_kernel_wall_seconds": projected_remaining,
                    "remaining_server_timeout_seconds": remaining_timeout,
                    "projected_remaining_fits_server_timeout": projected_remaining
                    < remaining_timeout,
                    "prior_attempt_server_timeout_caps_seconds": args.prior_attempt_cap_seconds,
                    "allocated_gpu_device_time_cap_seconds": 2 * sum(time_caps),
                    "runner_gpu_wall_time_s": report["gpu_wall_time_s"],
                    "kernel_usage": kernel,
                    "vlm_requests": 0,
                },
                indent=2,
            )
        )
        return
    if args.out is None:
        parser.error("--remaining requires --out")
    if args.remaining_timeout_seconds is not None:
        parser.error("--remaining-timeout-seconds applies to smoke validation")
    finalize(
        args.smoke.resolve(), args.remaining.resolve(), args.out.resolve(), args.prior_attempt_cap_seconds
    )
    print(f"Verified 24 DIFT records and wrote 96 proposed requests to {args.out}.")


if __name__ == "__main__":
    main()
