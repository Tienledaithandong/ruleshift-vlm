"""Packet construction and synthetic CPU dry run for the P2 controlled pilot."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from ruleshift.evaluator.blink_representation_controlled import (
    ANSWER_INSTRUCTION,
    BALANCE,
    CONDITIONS,
    CONDITION_LABELS,
    DATASET_ID,
    DATASET_REVISION,
    DATASET_SPLIT,
    EXPERIMENT_ID,
    MAX_NEW_TOKENS,
    MODEL_BACKEND_ID,
    MODEL_ID,
    MODEL_REVISION,
    P2_REPO_FILE,
    P2_REPO_FILE_SHA256,
    P2_REPO_REVISION,
    PRIOR_EXPERIMENT,
    REQUEST_CAP,
    SAMPLING_SEED,
    SCHEMA_VERSION,
    TASKS,
    TASK_SHORT,
    TOTAL_SAMPLES,
    SourceRow,
    build_perception_program,
    choice_labels,
    load_source_rows,
    prior_exclusions,
    render_prompt,
    score_predictions,
    select_samples,
    sha256_file,
    sha256_json,
    sha256_text,
    utc_now,
    write_json,
    write_jsonl,
)


def _safe_image_name(source_path: str, digest: str) -> str:
    suffix = Path(source_path).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        suffix = ".jpg"
    return digest[:16] + suffix


def _image_records(row: SourceRow, base: Path) -> list[dict[str, Any]]:
    records = []
    for image in row.images:
        records.append({
            "path": (base / _safe_image_name(str(image["source_path"]), str(image["sha256"]))).as_posix(),
            "sha256": image["sha256"],
            "width": image["width"],
            "height": image["height"],
        })
    return records


def build_request_plan(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    requests = []
    for sample in samples:
        for condition in CONDITIONS:
            image_slots = [] if condition == "R0" else list(sample["image_paths"])
            text_slots = {}
            if condition == "R2":
                image_slots.append("{{RAW_TOOL_PREVIEW}}")
                text_slots["raw_tool_preview"] = "{{RAW_TOOL_PREVIEW}}"
            if condition == "R3":
                text_slots["perception_program"] = "{{PERCEPTION_PROGRAM}}"
            requests.append({
                "request_id": sample["sample_id"] + "-" + condition.lower(),
                "sample_id": sample["sample_id"],
                "source_idx": sample["source_idx"],
                "task": sample["task"],
                "condition": condition,
                "condition_label": CONDITION_LABELS[condition],
                "input_mode": "text" if condition == "R0" else "rgb",
                "image_slots": image_slots,
                "text_slots": text_slots,
                "text_template": "base" if condition in ("R0", "R1") else "base_plus_raw_tool_instruction" if condition == "R2" else "base_plus_perception_program",
                "tool_payload_required": condition in ("R2", "R3"),
                "tool_payload_status": "PENDING_AUTHORISED_TOOL_STAGE" if condition in ("R2", "R3") else "NOT_REQUIRED",
                "max_new_tokens": MAX_NEW_TOKENS,
                "execution_status": "NOT_EXECUTED",
                "executed": False,
            })
    return {
        "schema_version": "blink-representation-controlled-request-plan-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "BLOCKED_PENDING_TOOL_OUTPUTS_AND_HUMAN_GO",
        "request_cap": REQUEST_CAP,
        "planned_requests": len(requests),
        "executed_requests": 0,
        "conditions": {condition: CONDITION_LABELS[condition] for condition in CONDITIONS},
        "notes": [
            "This is a frozen request-position plan, not an executable R2/R3 manifest.",
            "R2/R3 payloads must be produced in a separately authorised tool stage, then byte-hashed and frozen before any VLM call.",
            "No real model request has been made.",
        ],
        "requests": requests,
    }


def build_synthetic_record(row: SourceRow) -> dict[str, Any]:
    digest = sha256_text(SAMPLING_SEED + "|synthetic|" + row.idx)
    if row.task == "Object_Localization":
        detections = []
        for index in range(3):
            offset = int(digest[index * 4:index * 4 + 4], 16)
            x0 = 80 + (offset % 240)
            y0 = 60 + ((offset // 7) % 220)
            detections.append({
                "label": "synthetic-object",
                "confidence": round(0.40 + ((offset % 55) / 100.0), 4),
                "bbox": [x0, y0, min(999, x0 + 180), min(999, y0 + 150)],
            })
        return {
            "schema_version": "blink-raw-tool-record-v1",
            "task": row.task,
            "sample_id": row.idx,
            "tool": "SYNTHETIC_DETECTOR",
            "tool_revision": "synthetic-cpu-only",
            "query": row.question,
            "detections": detections,
            "provenance": "SYNTHETIC_PIPELINE_TEST_ONLY",
        }
    scores = {}
    for index, label in enumerate(("A", "B", "C", "D")):
        scores[label] = round(0.20 + (int(digest[index * 4:index * 4 + 4], 16) % 75) / 100.0, 6)
    xs = [120, 300, 480, 660]
    ys = [160, 360, 560, 760]
    coords = [value for point in zip(xs, ys) for value in point]
    return {
        "schema_version": "blink-raw-tool-record-v1",
        "task": row.task,
        "sample_id": row.idx,
        "tool": "SYNTHETIC_DIFT",
        "tool_revision": "synthetic-cpu-only",
        "scores": scores,
        "tgt_coords": coords,
        "source_coord": [500, 500],
        "provenance": "SYNTHETIC_PIPELINE_TEST_ONLY",
    }


def make_preview(row: SourceRow, record: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (512, 512), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 511, 30), fill=(180, 20, 20))
    draw.text((8, 8), "SYNTHETIC TOOL PREVIEW - NOT REAL EVIDENCE", fill=(255, 255, 255))
    if row.task == "Object_Localization":
        for detection in record["detections"]:
            scaled = [int(value * 511 / 999) for value in detection["bbox"]]
            draw.rectangle(tuple(scaled), outline=(20, 120, 220), width=3)
            draw.text((scaled[0] + 4, max(35, scaled[1] + 4)), detection["label"], fill=(20, 80, 160))
    else:
        for y in range(32, 512):
            shade = int(240 - (y - 32) * 120 / 480)
            draw.line((0, y, 511, y), fill=(shade, shade, 245))
        for index, letter in enumerate(("A", "B", "C", "D")):
            x = 60 + index * 120
            y = 180 + (index % 2) * 180
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(200, 0, 0), width=3)
            draw.text((x + 12, y - 6), letter, fill=(160, 0, 0))
    image.save(path, format="PNG")


def build_packet(
    packet_root: Path,
    raw_root: Path,
    prior_manifest: Path,
    *,
    build_synthetic: bool = True,
) -> dict[str, Any]:
    rows_by_task = load_source_rows(raw_root)
    excluded_ids, excluded_hashes = prior_exclusions(prior_manifest)
    selected, selection_audit = select_samples(rows_by_task, excluded_ids, excluded_hashes)
    if packet_root.exists() and any(packet_root.iterdir()):
        raise FileExistsError("packet root is not empty: " + str(packet_root))
    packet_root.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    public_samples: list[dict[str, Any]] = []
    reference_samples: list[dict[str, Any]] = []
    for row in selected:
        counters[row.task] += 1
        sample_id = "brc-" + TASK_SHORT[row.task] + "-" + str(counters[row.task]).zfill(2)
        relative_dir = Path("images") / TASK_SHORT[row.task] / sample_id
        image_records = _image_records(row, relative_dir)
        for image, entry in zip(image_records, row.images):
            target = packet_root / image["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry["bytes"])
        public_samples.append({
            "sample_id": sample_id,
            "task": row.task,
            "source_idx": row.idx,
            "question": row.question,
            "official_prompt": row.official_prompt,
            "choices": list(row.choices),
            "image_paths": [image["path"] for image in image_records],
            "image_sha256s": [image["sha256"] for image in image_records],
            "image_sizes": [[image["width"], image["height"]] for image in image_records],
            "image_cluster_id": "imgcluster-" + sha256_text(row.image_cluster_key)[:12],
            "image_cluster_size": selection_audit["selected_clusters"][sample_id]["size"],
            "tool_payload_status": "PENDING_AUTHORISED_TOOL_STAGE",
        })
        reference_samples.append({
            "sample_id": sample_id,
            "task": row.task,
            "source_idx": row.idx,
            "answer": row.answer,
            "answer_index": choice_labels(len(row.choices)).index(row.answer),
            "choices": list(row.choices),
        })
    public = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "status": "PREREGISTERED_PROPOSED_NOT_RUN",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": DATASET_SPLIT,
        "sampling_seed": SAMPLING_SEED,
        "task_counts": dict(Counter(sample["task"] for sample in public_samples)),
        "condition_order": list(CONDITIONS),
        "samples": public_samples,
    }
    reference = {
        "schema_version": SCHEMA_VERSION + "-reference",
        "experiment_id": EXPERIMENT_ID,
        "warning": "PRIVILEGED: answer labels. Never place this file in a model request directory.",
        "answer_counts": dict(Counter(sample["answer"] for sample in reference_samples)),
        "samples": reference_samples,
    }
    write_json(packet_root / "public_manifest.json", public)
    write_json(packet_root / "reference_manifest.json", reference)
    source_files = {}
    for task in TASKS:
        path = raw_root / task / "val-00000-of-00001.parquet"
        source_files[task] = {
            "path": path.as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "rows": len(rows_by_task[task]),
        }
    selection_audit.update({
        "schema_version": SCHEMA_VERSION + "-selection",
        "experiment_id": EXPERIMENT_ID,
        "source_files": source_files,
        "prior_experiment": PRIOR_EXPERIMENT,
        "prior_manifest": prior_manifest.as_posix(),
        "prior_manifest_sha256": sha256_file(prior_manifest),
        "prior_source_ids": len(excluded_ids),
        "prior_image_hashes": len(excluded_hashes),
        "selected_task_label_counts": {
            task: {label: sum(1 for row in selected if row.task == task and row.answer == label) for label in BALANCE[task]}
            for task in TASKS
        },
    })
    write_json(packet_root / "selection_audit.json", selection_audit)
    plan = build_request_plan(public_samples)
    write_json(packet_root / "request_plan.json", plan)
    source_manifest = {
        "schema_version": SCHEMA_VERSION + "-sources",
        "generated_at": utc_now(),
        "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION, "split": DATASET_SPLIT},
        "p2_repo": {
            "url": "https://github.com/AISmartPerception/perception-programs",
            "revision": P2_REPO_REVISION,
            "file": P2_REPO_FILE,
            "file_sha256": P2_REPO_FILE_SHA256,
            "license": "MIT",
        },
        "prior_manifest": {"experiment_id": PRIOR_EXPERIMENT, "sha256": sha256_file(prior_manifest)},
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "backend_id": MODEL_BACKEND_ID},
        "tools": {
            "Object_Localization": {
                "name": "LLMDet",
                "status": "NOT_RUN_NO_RELEASED_INTERMEDIATES",
                "checkpoint": "iSEE-Laboratory/LLMDet Swin-T tiny.pth 2,262,911,558 bytes; no tool checkpoint hash pinned in this CPU packet",
            },
            "Semantic_Correspondence": {
                "name": "DIFT",
                "status": "NOT_RUN_NO_RELEASED_INTERMEDIATES",
                "checkpoint": "Tsingularity/dift plus Stable Diffusion feature extractor; no tool checkpoint hash pinned in this CPU packet",
            },
        },
        "prompt_policy": "adapted neutral instruction; official P2 one-shot ICL was audited but is not used in this controlled packet",
    }
    write_json(packet_root / "source_manifest.json", source_manifest)
    synthetic_summary: dict[str, Any] = {"built": False}
    if build_synthetic:
        synthetic_root = packet_root / "synthetic"
        records = []
        programs = []
        payloads = []
        for sample in public_samples:
            row = next(item for item in selected if item.idx == sample["source_idx"])
            record = build_synthetic_record(row)
            record["sample_id"] = sample["sample_id"]
            program_text, program = build_perception_program(record)
            preview = synthetic_root / "raw_tool_previews" / (sample["sample_id"] + ".png")
            make_preview(row, record, preview)
            record_hash = sha256_json(record)
            record["record_sha256"] = record_hash
            records.append(record)
            programs.append({
                "sample_id": sample["sample_id"],
                "task": sample["task"],
                "perception_program": program_text,
                "program": program,
                "tool_record_sha256": record_hash,
            })
            for condition in CONDITIONS:
                request_id = sample["sample_id"] + "-" + condition.lower()
                pp = program_text if condition == "R3" else None
                prompt = render_prompt(sample, condition, pp)
                image_paths = list(sample["image_paths"])
                if condition == "R2":
                    image_paths.append(preview.relative_to(packet_root).as_posix())
                if condition == "R0":
                    image_paths = []
                image_hashes = []
                for image_path in image_paths:
                    if image_path in sample["image_paths"]:
                        index = sample["image_paths"].index(image_path)
                        image_hashes.append(sample["image_sha256s"][index])
                    elif condition == "R2" and image_path == preview.relative_to(packet_root).as_posix():
                        image_hashes.append(sha256_file(preview))
                    else:
                        raise ValueError("unhashed image path: " + image_path)
                payload = {
                    "schema_version": "blink-representation-controlled-synthetic-payload-v2",
                    "evidence_class": "SYNTHETIC_PIPELINE_TEST_ONLY",
                    "request_id": request_id,
                    "sample_id": sample["sample_id"],
                    "task": sample["task"],
                    "condition": condition,
                    "input_mode": "text" if condition == "R0" else "rgb",
                    "prompt": prompt,
                    "prompt_sha256": sha256_text(prompt),
                    "image_paths": image_paths,
                    "image_sha256s": image_hashes,
                    "tool_record_path": "synthetic/raw_tool_records.jsonl" if condition in ("R2", "R3") else None,
                    "tool_record_sha256": record_hash if condition in ("R2", "R3") else None,
                    "raw_tool_preview_sha256": sha256_file(preview) if condition == "R2" else None,
                    "perception_program_sha256": sha256_text(program_text) if condition == "R3" else None,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
                payload["payload_sha256"] = sha256_json(payload)
                payloads.append(payload)
        write_jsonl(synthetic_root / "raw_tool_records.jsonl", records)
        write_jsonl(synthetic_root / "perception_programs.jsonl", programs)
        write_jsonl(synthetic_root / "request_payloads.jsonl", payloads)
        fake_responses = []
        for payload in payloads:
            sample = next(item for item in public_samples if item["sample_id"] == payload["sample_id"])
            labels = choice_labels(len(sample["choices"]))
            prediction = labels[int(sha256_text(payload["request_id"])[:8], 16) % len(labels)]
            fake_responses.append({
                "schema_version": "blink-representation-controlled-synthetic-response-v1",
                "evidence_class": "SYNTHETIC_PIPELINE_TEST_ONLY",
                "request_id": payload["request_id"],
                "text": prediction,
                "backend_id": "SYNTHETIC_DETERMINISTIC_CPU",
                "input_tokens": len(payload["prompt"].split()),
                "output_tokens": 1,
                "latency_ms": 0.0,
            })
        write_jsonl(synthetic_root / "responses.jsonl", fake_responses)
        scores = score_predictions(payloads, fake_responses, reference_samples)
        scores["evidence_class"] = "SYNTHETIC_PIPELINE_TEST_ONLY"
        scores["warning"] = "These numbers test the parser and scorer only. They are not model evidence."
        write_json(synthetic_root / "scores.json", scores)
        synthetic_summary = {
            "built": True,
            "evidence_class": "SYNTHETIC_PIPELINE_TEST_ONLY",
            "records": len(records),
            "programs": len(programs),
            "payloads": len(payloads),
            "responses": len(fake_responses),
            "scores_sha256": sha256_file(synthetic_root / "scores.json"),
        }
    checksums = []
    for path in sorted(packet_root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksums.append(sha256_file(path) + "  " + path.relative_to(packet_root).as_posix())
    (packet_root / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "packet_root": packet_root.as_posix(),
        "samples": len(public_samples),
        "requests_planned": len(plan["requests"]),
        "executed_requests": 0,
        "selected_label_counts": dict(Counter(sample["answer"] for sample in reference_samples)),
        "synthetic": synthetic_summary,
        "checksums_sha256": sha256_file(packet_root / "checksums.sha256"),
    }
    write_json(packet_root / "build_summary.json", summary)
    return summary
