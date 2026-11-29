"""Frozen BLINK re-baseline packet, runner, and scoring.

The packet uses only official BLINK validation examples.  The visual arm sees
the official images and prompt; the matched text-only diagnostic arm sees the
same prompt and choices but no pixels.  No answer labels are placed in model
requests.  This module does not train, tune prompts after inference, or retry
a failed call.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from ruleshift.agents.vlm_backend import ModelRequest

EXPERIMENT_ID = "blink_qwen7b_nf4_rebaseline_v1"
BRANCH = "research/external-benchmark-rebaseline"
TASKS = ("Object_Localization", "Semantic_Correspondence", "Spatial_Relation")
TASK_SHORT = {
    "Object_Localization": "ol",
    "Semantic_Correspondence": "sc",
    "Spatial_Relation": "sr",
}
SAMPLES_PER_TASK = 20
TOTAL_SAMPLES = SAMPLES_PER_TASK * len(TASKS)
REQUEST_CAP = TOTAL_SAMPLES * 2
MAX_NEW_TOKENS = 8
SAMPLING_SEED = "blink-qwen7b-nf4-rebaseline-v1-2026-11-27"
BOOTSTRAP_SEED = 20261127
BOOTSTRAP_ITERATIONS = 10000
DATASET_ID = "BLINK-Benchmark/BLINK"
DATASET_REVISION = "a3666eb249237ba3d5eca8db21176cc47967e040"
DATASET_SPLIT = "validation"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MODEL_BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"
PROMPT_VERSION = "blink-official-mcq-v1"
ANSWER_INSTRUCTION = (
    "Answer with exactly one option label in parentheses, for example (A). "
    "Do not include any other text."
)
OFFICIAL_MATCHING_ADAPTATION = (
    "BLINK's released evaluator exact-matches the prediction string against the "
    "gold label; its optional GPT-3.5 re-matcher was not used. The model was "
    "asked for one canonical option label so exact official-format scoring is "
    "possible offline. This is a three-subtask validation subset, not the full "
    "14-task benchmark or a leaderboard run."
)
SCHEMA_VERSION = "blink-rebaseline-packet-v1"
IMAGE_SUFFIXES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG\r\n\x1a\n": ".png", b"GIF87a": ".gif", b"GIF89a": ".gif"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def choice_labels(count: int) -> tuple[str, ...]:
    if count < 2 or count > 8:
        raise ValueError(f"unsupported option count: {count}")
    return tuple(f"({chr(65 + index)})" for index in range(count))


def _image_extension(payload: bytes) -> str:
    for magic, suffix in IMAGE_SUFFIXES.items():
        if payload.startswith(magic):
            return suffix
    raise ValueError("unrecognized official image encoding")


def _ordered_rows(task: str, raw_root: Path) -> list[dict[str, Any]]:
    path = raw_root / task / "val-00000-of-00001.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"official BLINK validation shard missing: {path}")
    rows = pq.read_table(path).to_pylist()
    if not rows:
        raise ValueError(f"empty official shard: {path}")
    return rows


def _selection_rank(source_idx: str) -> str:
    return hashlib.sha256(f"{SAMPLING_SEED}|{source_idx}".encode("utf-8")).hexdigest()


def _image_entries(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index in range(1, 5):
        value = row.get(f"image_{index}")
        if value is None:
            continue
        if not isinstance(value, Mapping) or not isinstance(value.get("bytes"), bytes):
            raise ValueError(f"malformed image_{index} for {row.get('idx')}")
        payload = value["bytes"]
        if not payload:
            raise ValueError(f"empty image_{index} for {row.get('idx')}")
        entries.append({"index": index, "bytes": payload, "source_path": str(value.get("path") or f"image_{index}")})
    if not entries:
        raise ValueError(f"no images for {row.get('idx')}")
    return entries


def _component_id(sample_ids: Iterable[str]) -> str:
    return "imgcluster-" + sha256_bytes("\n".join(sorted(sample_ids)).encode("utf-8"))[:12]


def _cluster_assignments(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    parent = {row["sample_id"]: row["sample_id"] for row in rows}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    by_image: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for digest in row["image_sha256s"]:
            by_image[digest].append(row["sample_id"])
    for ids in by_image.values():
        for other in ids[1:]:
            union(ids[0], other)
    components: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        components[find(row["sample_id"])].append(row["sample_id"])
    mapping: dict[str, dict[str, Any]] = {}
    for ids in components.values():
        cluster_id = _component_id(ids)
        for sample_id in ids:
            mapping[sample_id] = {"cluster_id": cluster_id, "cluster_size": len(ids), "sample_ids": sorted(ids)}
    return mapping


def _audit_selection(task: str, all_rows: Sequence[dict[str, Any]], selected: Sequence[dict[str, Any]]) -> dict[str, Any]:
    full_by_image: dict[str, list[str]] = defaultdict(list)
    full_by_set: dict[str, list[str]] = defaultdict(list)
    for row in all_rows:
        entries = _image_entries(row)
        hashes = [sha256_bytes(entry["bytes"]) for entry in entries]
        for digest in hashes:
            full_by_image[digest].append(str(row["idx"]))
        full_by_set[sha256_bytes("\n".join(hashes).encode("utf-8"))].append(str(row["idx"]))
    selected_by_image: dict[str, list[str]] = defaultdict(list)
    for row in selected:
        for digest in (sha256_bytes(entry["bytes"]) for entry in _image_entries(row)):
            selected_by_image[digest].append(str(row["idx"]))
    return {
        "task": task,
        "source_split_rows": len(all_rows),
        "source_choice_counts": {str(key): value for key, value in sorted(Counter(len(row["choices"]) for row in all_rows).items())},
        "selected_rows": len(selected),
        "selected_choice_counts": {str(key): value for key, value in sorted(Counter(len(row["choices"]) for row in selected).items())},
        "selected_answer_counts": dict(sorted(Counter(row["answer"] for row in selected).items())),
        "source_image_duplicate_groups": {
            digest: ids for digest, ids in sorted(full_by_image.items()) if len(ids) > 1
        },
        "source_image_set_duplicate_groups": {
            digest: ids for digest, ids in sorted(full_by_set.items()) if len(ids) > 1
        },
        "selected_shared_image_groups": {
            digest: ids for digest, ids in sorted(selected_by_image.items()) if len(ids) > 1
        },
    }


def build_packet(raw_root: Path, output_root: Path) -> dict[str, Any]:
    """Build the immutable 60-sample/120-request packet once."""

    raw_root = raw_root.resolve()
    output_root = output_root.resolve()
    if (output_root / "public_manifest.json").exists() or (output_root / "request_manifest.json").exists():
        raise FileExistsError(f"packet already exists; refusing to overwrite: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "images").mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    audit: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "sampling_seed": SAMPLING_SEED, "tasks": {}}
    source_files: dict[str, Any] = {}
    for task in TASKS:
        all_rows = _ordered_rows(task, raw_root)
        parquet_path = raw_root / task / "val-00000-of-00001.parquet"
        source_files[task] = {
            "path": parquet_path.relative_to(raw_root).as_posix(),
            "sha256": sha256_file(parquet_path),
            "size_bytes": parquet_path.stat().st_size,
        }
        ranked = sorted(all_rows, key=lambda row: (_selection_rank(str(row["idx"])), str(row["idx"])))
        selected = ranked[:SAMPLES_PER_TASK]
        audit["tasks"][task] = _audit_selection(task, all_rows, selected)
        for rank, row in enumerate(selected, start=1):
            sample_id = f"blink-{TASK_SHORT[task]}-{rank:02d}"
            source_idx = str(row["idx"])
            choices = tuple(str(item) for item in row["choices"])
            labels = choice_labels(len(choices))
            answer = str(row["answer"]).strip()
            if answer not in labels:
                raise ValueError(f"official answer {answer!r} is not one of {labels!r} for {source_idx}")
            official_prompt = str(row["prompt"])
            for label in labels:
                if label not in official_prompt:
                    raise ValueError(f"official prompt for {source_idx} omits {label}")
            model_prompt = official_prompt.rstrip("\n") + "\n\n" + ANSWER_INSTRUCTION
            entries = _image_entries(row)
            hashes = tuple(sha256_bytes(entry["bytes"]) for entry in entries)
            image_set_hash = sha256_bytes("\n".join(hashes).encode("utf-8"))
            sample_dir = output_root / "images" / TASK_SHORT[task] / sample_id
            sample_dir.mkdir(parents=True, exist_ok=False)
            image_records: list[dict[str, Any]] = []
            for image_number, (entry, digest) in enumerate(zip(entries, hashes), start=1):
                suffix = _image_extension(entry["bytes"])
                original_name = Path(entry["source_path"]).name
                filename = original_name if Path(original_name).suffix.lower() == suffix else f"image_{image_number}{suffix}"
                image_path = sample_dir / filename
                image_path.write_bytes(entry["bytes"])
                with Image.open(io.BytesIO(entry["bytes"])) as image:
                    rgb = image.convert("RGB")
                    width, height = rgb.size
                image_records.append({
                    "path": image_path.relative_to(output_root).as_posix(),
                    "sha256": digest,
                    "source_path": entry["source_path"],
                    "width": width,
                    "height": height,
                    "size_bytes": len(entry["bytes"]),
                })
            sample_rows.append({
                "sample_id": sample_id,
                "task": task,
                "source_idx": source_idx,
                "source_split": DATASET_SPLIT,
                "selection_rank": rank,
                "selection_key_sha256": _selection_rank(source_idx),
                "question": str(row["question"]),
                "sub_task": str(row.get("sub_task") or ""),
                "choices": list(choices),
                "choice_labels": list(labels),
                "official_prompt": official_prompt,
                "official_prompt_sha256": sha256_bytes(official_prompt.encode("utf-8")),
                "model_prompt": model_prompt,
                "model_prompt_sha256": sha256_bytes(model_prompt.encode("utf-8")),
                "images": image_records,
                "image_sha256s": list(hashes),
                "image_set_sha256": image_set_hash,
            })
            references[sample_id] = {
                "sample_id": sample_id,
                "source_idx": source_idx,
                "answer": answer,
                "answer_index": labels.index(answer),
                "choice_count": len(choices),
                "random_choice_probability": 1.0 / len(choices),
            }

    clusters = _cluster_assignments(sample_rows)
    for sample in sample_rows:
        assignment = clusters[sample["sample_id"]]
        sample["image_cluster_id"] = assignment["cluster_id"]
        sample["image_cluster_size"] = assignment["cluster_size"]
        sample["image_cluster_sample_ids"] = assignment["sample_ids"]

    sample_by_id = {sample["sample_id"]: sample for sample in sample_rows}
    requests: list[dict[str, Any]] = []
    call_index = 0
    for task in TASKS:
        ordered = sorted((sample for sample in sample_rows if sample["task"] == task), key=lambda item: item["selection_rank"])
        for sample in ordered:
            for condition, suffix, mode in (("visual", "v", "rgb"), ("text_only", "t", "text")):
                call_index += 1
                request_id = f"blink-{TASK_SHORT[task]}-{sample['selection_rank']:02d}-{suffix}"
                candidate_hash = "sha256:" + sha256_bytes(f"{EXPERIMENT_ID}|{sample['source_idx']}".encode("utf-8"))
                requests.append({
                    "request_id": request_id,
                    "call_index": call_index,
                    "sample_id": sample["sample_id"],
                    "condition": condition,
                    "task": task,
                    "source_idx": sample["source_idx"],
                    "input_mode": mode,
                    "prompt": sample["model_prompt"],
                    "prompt_sha256": sample["model_prompt_sha256"],
                    "official_prompt_sha256": sample["official_prompt_sha256"],
                    "choices": sample["choices"],
                    "answer_labels": sample["choice_labels"],
                    "candidate_hash": candidate_hash,
                    "image_paths": [image["path"] for image in sample["images"]] if mode == "rgb" else [],
                    "image_sha256s": list(sample["image_sha256s"]) if mode == "rgb" else [],
                    "image_set_sha256": sample["image_set_sha256"],
                    "image_cluster_id": sample["image_cluster_id"],
                    "image_cluster_size": sample["image_cluster_size"],
                    "max_new_tokens": MAX_NEW_TOKENS,
                })

    public_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "branch": BRANCH,
        "dataset": {"repo_id": DATASET_ID, "revision": DATASET_REVISION, "split": DATASET_SPLIT, "source_files": source_files},
        "model": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "backend_id": MODEL_BACKEND_ID, "quantization": "NF4, double quant, FP16 compute, SDPA, one T4"},
        "sampling": {
            "rule": "ascending sha256(SAMPLING_SEED + '|' + official source idx); first 20 per task",
            "seed": SAMPLING_SEED,
            "samples_per_task": SAMPLES_PER_TASK,
            "independent_of_model_outputs": True,
            "replacement_after_inference": False,
        },
        "prompt": {
            "source": "official BLINK validation prompt field, preserved verbatim as official_prompt",
            "model_prompt_construction": "official_prompt.rstrip('\\n') + blank line + ANSWER_INSTRUCTION",
            "answer_instruction": ANSWER_INSTRUCTION,
            "same_model_prompt_in_both_conditions": True,
            "evaluator_matching_adaptation": OFFICIAL_MATCHING_ADAPTATION,
        },
        "request_order": "task order Object_Localization, Semantic_Correspondence, Spatial_Relation; selection rank; visual then text_only",
        "request_cap": REQUEST_CAP,
        "total_samples": TOTAL_SAMPLES,
        "samples": sample_rows,
        "image_clusters": {
            "definition": "connected components of selected samples linked by an identical image SHA-256",
            "count": len({sample["image_cluster_id"] for sample in sample_rows}),
            "clusters": [
                {
                    "cluster_id": cluster_id,
                    "sample_ids": sorted(sample["sample_id"] for sample in sample_rows if sample["image_cluster_id"] == cluster_id),
                    "size": sum(1 for sample in sample_rows if sample["image_cluster_id"] == cluster_id),
                }
                for cluster_id in sorted({sample["image_cluster_id"] for sample in sample_rows})
            ],
        },
    }
    request_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "request_cap": REQUEST_CAP,
        "request_count": len(requests),
        "requests": requests,
    }
    reference_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "privileged": True,
        "references": [references[sample["sample_id"]] for sample in sorted(sample_rows, key=lambda item: item["sample_id"])],
    }
    config_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "branch": BRANCH,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": DATASET_SPLIT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "backend_id": MODEL_BACKEND_ID,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": 0,
        "answer_instruction": ANSWER_INSTRUCTION,
        "prompt_version": PROMPT_VERSION,
        "request_cap": REQUEST_CAP,
        "samples_per_task": SAMPLES_PER_TASK,
        "tasks": list(TASKS),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    audit["selected_image_cluster_count"] = len({sample["image_cluster_id"] for sample in sample_rows})
    audit["selected_image_cluster_sizes"] = dict(sorted(Counter(sample["image_cluster_size"] for sample in sample_rows).items()))
    audit["sampling_rule"] = public_manifest["sampling"]["rule"]
    audit["source_files"] = source_files

    write_json(output_root / "public_manifest.json", public_manifest)
    write_json(output_root / "request_manifest.json", request_manifest)
    write_json(output_root / "reference_manifest.json", reference_manifest)
    write_json(output_root / "config_manifest.json", config_manifest)
    write_json(output_root / "selection_audit.json", audit)
    digest = compute_bundle_digest(output_root)
    build_metadata = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "built_at": utc_now(),
        "artifact_digest": digest,
        "sample_count": len(sample_rows),
        "request_count": len(requests),
        "task_counts": {task: sum(1 for sample in sample_rows if sample["task"] == task) for task in TASKS},
        "selection_audit_sha256": sha256_file(output_root / "selection_audit.json"),
        "python_note": "Built from pinned official parquet shards; original image bytes are preserved.",
    }
    write_json(output_root / "build_metadata.json", build_metadata)
    checksum_paths = [
        output_root / "public_manifest.json",
        output_root / "request_manifest.json",
        output_root / "reference_manifest.json",
        output_root / "config_manifest.json",
        output_root / "selection_audit.json",
        output_root / "build_metadata.json",
    ]
    checksum_paths.extend(sorted((output_root / "images").rglob("*")))
    checksum_lines = [f"{sha256_file(path)}  {path.relative_to(output_root).as_posix()}" for path in checksum_paths if path.is_file()]
    (output_root / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return build_metadata


def _bundle_files(root: Path) -> dict[str, Path]:
    return {
        "public": root / "public_manifest.json",
        "request": root / "request_manifest.json",
        "reference": root / "reference_manifest.json",
        "config": root / "config_manifest.json",
        "audit": root / "selection_audit.json",
    }


def compute_bundle_digest(root: Path) -> str:
    files = _bundle_files(root)
    payload: dict[str, Any] = {}
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"bundle file missing: {path}")
        payload[name] = json.loads(path.read_text(encoding="utf-8"))
    image_root = root / "images"
    payload["images"] = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(image_root.rglob("*"))
        if path.is_file()
    }
    return sha256_json(payload)


def load_bundle(root: Path) -> dict[str, Any]:
    root = root.resolve()
    files = _bundle_files(root)
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"bundle file missing: {path}")
    public = json.loads(files["public"].read_text(encoding="utf-8"))
    request_manifest = json.loads(files["request"].read_text(encoding="utf-8"))
    reference_manifest = json.loads(files["reference"].read_text(encoding="utf-8"))
    config = json.loads(files["config"].read_text(encoding="utf-8"))
    audit = json.loads(files["audit"].read_text(encoding="utf-8"))
    metadata_path = root / "build_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    digest = compute_bundle_digest(root)
    if metadata.get("artifact_digest") and metadata["artifact_digest"] != digest:
        raise ValueError("artifact digest mismatch")
    samples = {str(sample["sample_id"]): sample for sample in public["samples"]}
    references = {str(item["sample_id"]): item for item in reference_manifest["references"]}
    if set(samples) != set(references):
        raise ValueError("sample/reference set mismatch")
    images: dict[str, np.ndarray] = {}
    for sample in samples.values():
        for image in sample["images"]:
            path = root / image["path"]
            payload = path.read_bytes()
            if sha256_bytes(payload) != image["sha256"]:
                raise ValueError(f"image hash mismatch: {image['path']}")
            with Image.open(io.BytesIO(payload)) as opened:
                images[image["path"]] = np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()
    requests = list(request_manifest["requests"])
    return {
        "root": root,
        "public": public,
        "request_manifest": request_manifest,
        "reference_manifest": reference_manifest,
        "config": config,
        "selection_audit": audit,
        "build_metadata": metadata,
        "samples": samples,
        "references": references,
        "requests": requests,
        "images": images,
        "artifact_digest": digest,
    }


def make_model_request(bundle: Mapping[str, Any], request: Mapping[str, Any]) -> ModelRequest:
    input_mode = str(request["input_mode"])
    if input_mode == "rgb":
        arrays = [bundle["images"][path] for path in request["image_paths"]]
        if not arrays:
            raise ValueError(f"visual request has no image: {request['request_id']}")
        image = arrays[0] if len(arrays) == 1 else None
        images = tuple(arrays) if len(arrays) > 1 else None
        image_hash = f"sha256:{request['image_set_sha256']}"
    else:
        image = None
        images = None
        image_hash = "none"
    return ModelRequest(
        model_id=MODEL_ID,
        prompt=str(request["prompt"]),
        image_hash=image_hash,
        history_hash="none",
        available_actions=tuple(str(item) for item in request["choices"]),
        candidate_hash=str(request["candidate_hash"]),
        decoding_seed=0,
        max_new_tokens=int(request["max_new_tokens"]),
        prompt_version=PROMPT_VERSION,
        candidate_rules=(),
        revision=MODEL_REVISION,
        dtype="nf4_float16_compute",
        backend_id=MODEL_BACKEND_ID,
        do_sample=False,
        device="cuda",
        input_mode=input_mode,
        image=image,
        images=images,
    )


def parse_choice(raw_text: str, allowed: Sequence[str]) -> str:
    normalized = str(raw_text).strip()
    if normalized in set(allowed):
        return normalized
    raise ValueError(f"response is not exactly one allowed option label: {normalized!r}")


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    ordered = sorted(float(value) for value in values)
    return {
        "n": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "median": ordered[len(ordered) // 2] if len(ordered) % 2 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0,
        "min": ordered[0],
        "max": ordered[-1],
    }


def _accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    valid = sum(1 for record in records if record.get("valid"))
    correct = sum(1 for record in records if record.get("correct"))
    return {
        "n": n,
        "valid": valid,
        "correct": correct,
        "accuracy": (correct / n) if n else None,
        "valid_response_rate": (valid / n) if n else None,
        "accuracy_among_valid": (correct / valid) if valid else None,
    }


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("empty percentile input")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _cluster_interval(samples: Sequence[str], records_by_sample: Mapping[str, Mapping[str, Mapping[str, Any]]], cluster_map: Mapping[str, str], rng: random.Random) -> dict[str, Any]:
    units: dict[str, list[str]] = defaultdict(list)
    for sample_id in samples:
        units[cluster_map.get(sample_id, sample_id)].append(sample_id)
    point_visual = _accuracy([records_by_sample[sample_id]["visual"] for sample_id in samples])
    point_text = _accuracy([records_by_sample[sample_id]["text_only"] for sample_id in samples])
    point_diff = (point_visual["accuracy"] or 0.0) - (point_text["accuracy"] or 0.0)
    draws_visual: list[float] = []
    draws_text: list[float] = []
    draws_diff: list[float] = []
    cluster_ids = sorted(units)
    for _ in range(BOOTSTRAP_ITERATIONS):
        selected: list[str] = []
        for _ in cluster_ids:
            selected.extend(units[cluster_ids[rng.randrange(len(cluster_ids))]])
        v = _accuracy([records_by_sample[sample_id]["visual"] for sample_id in selected])
        t = _accuracy([records_by_sample[sample_id]["text_only"] for sample_id in selected])
        draws_visual.append(v["accuracy"] or 0.0)
        draws_text.append(t["accuracy"] or 0.0)
        draws_diff.append((v["accuracy"] or 0.0) - (t["accuracy"] or 0.0))
    return {
        "cluster_count": len(units),
        "sample_count": len(samples),
        "iterations": BOOTSTRAP_ITERATIONS,
        "method": "percentile bootstrap resampling whole selected image clusters with replacement",
        "visual_accuracy": {"point": point_visual["accuracy"], "lower": _percentile(draws_visual, 0.025), "upper": _percentile(draws_visual, 0.975)},
        "text_only_accuracy": {"point": point_text["accuracy"], "lower": _percentile(draws_text, 0.025), "upper": _percentile(draws_text, 0.975)},
        "visual_minus_text": {"point": point_diff, "lower": _percentile(draws_diff, 0.025), "upper": _percentile(draws_diff, 0.975)},
    }


def _mcnemar_exact(visual_only: int, text_only: int) -> float | None:
    n = visual_only + text_only
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(visual_only, text_only) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def score_responses(bundle: Mapping[str, Any], evaluations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    refs = bundle["references"]
    by_request = {str(item["request_id"]): item for item in evaluations}
    by_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for request in bundle["requests"]:
        record = by_request.get(str(request["request_id"]))
        if record is not None:
            by_sample[str(request["sample_id"])][str(request["condition"])] = record
    complete_samples = [sample_id for sample_id in sorted(by_sample) if set(by_sample[sample_id]) == {"visual", "text_only"}]
    cluster_map = {str(sample_id): str(bundle["samples"][sample_id]["image_cluster_id"]) for sample_id in bundle["samples"]}

    def condition_records(condition: str, task: str | None = None) -> list[Mapping[str, Any]]:
        return [
            record
            for request in bundle["requests"]
            if request["condition"] == condition and (task is None or request["task"] == task)
            if (record := by_request.get(str(request["request_id"]))) is not None
        ]

    tasks_payload: dict[str, Any] = {}
    for task in TASKS:
        visual = _accuracy(condition_records("visual", task))
        text = _accuracy(condition_records("text_only", task))
        tasks_payload[task] = {"visual": visual, "text_only": text}
    visual_all = _accuracy(condition_records("visual"))
    text_all = _accuracy(condition_records("text_only"))
    random_expected = {
        task: sum(float(refs[sample_id]["random_choice_probability"]) for sample_id in bundle["samples"] if bundle["samples"][sample_id]["task"] == task) / SAMPLES_PER_TASK
        for task in TASKS
    }
    random_expected["overall"] = sum(float(ref["random_choice_probability"]) for ref in refs.values()) / len(refs)

    paired = {"both_correct": 0, "visual_only": 0, "text_only": 0, "both_wrong": 0}
    for sample_id in complete_samples:
        visual_correct = bool(by_sample[sample_id]["visual"].get("correct"))
        text_correct = bool(by_sample[sample_id]["text_only"].get("correct"))
        if visual_correct and text_correct:
            paired["both_correct"] += 1
        elif visual_correct:
            paired["visual_only"] += 1
        elif text_correct:
            paired["text_only"] += 1
        else:
            paired["both_wrong"] += 1
    paired["complete_pairs"] = len(complete_samples)
    paired["mcnemar_exact_two_sided_p"] = _mcnemar_exact(paired["visual_only"], paired["text_only"])
    paired["visual_minus_text_accuracy"] = (paired["visual_only"] - paired["text_only"]) / len(complete_samples) if complete_samples else None

    rng = random.Random(BOOTSTRAP_SEED)
    uncertainty = {
        "overall": _cluster_interval(complete_samples, by_sample, cluster_map, rng),
        "per_task": {
            task: _cluster_interval(
                [sample_id for sample_id in complete_samples if bundle["samples"][sample_id]["task"] == task],
                by_sample,
                cluster_map,
                rng,
            )
            for task in TASKS
        },
    }

    official_predictions = {}
    official_answers = {}
    for sample_id, ref in refs.items():
        record = by_sample.get(sample_id, {}).get("visual")
        if record and record.get("valid"):
            official_predictions[str(ref["source_idx"])] = str(record["parsed"])
        official_answers[str(ref["source_idx"])] = str(ref["answer"])
    official_tasks = {}
    for task in TASKS:
        indices = [
            str(ref["source_idx"])
            for sample_id, ref in refs.items()
            if bundle["samples"][sample_id]["task"] == task
        ]
        correct = sum(1 for idx in indices if official_predictions.get(idx) == official_answers[idx])
        official_tasks[task] = {"n": len(indices), "correct": correct, "accuracy": correct / len(indices)}
    official_macro = sum(item["accuracy"] for item in official_tasks.values()) / len(official_tasks)

    error_rows = []
    for evaluation in evaluations:
        if evaluation.get("condition") == "visual" and not evaluation.get("correct"):
            sample = bundle["samples"][str(evaluation["sample_id"])]
            ref = refs[str(evaluation["sample_id"])]
            error_rows.append({
                "request_id": evaluation["request_id"],
                "sample_id": evaluation["sample_id"],
                "task": sample["task"],
                "source_idx": sample["source_idx"],
                "raw_text": evaluation.get("raw_text"),
                "parsed": evaluation.get("parsed"),
                "valid": evaluation.get("valid"),
                "gold": ref["answer"],
                "choices": sample["choices"],
                "question": sample["question"],
            })

    token_stats = _stats([float(item["input_tokens"]) for item in evaluations if item.get("input_tokens") is not None])
    output_token_stats = _stats([float(item["output_tokens"]) for item in evaluations if item.get("output_tokens") is not None])
    latency_stats = _stats([float(item["latency_ms"]) for item in evaluations if item.get("latency_ms") is not None])
    return {
        "schema_version": "blink-rebaseline-results-v1",
        "experiment_id": EXPERIMENT_ID,
        "artifact_digest": bundle["artifact_digest"],
        "condition_results": {"visual": visual_all, "text_only": text_all},
        "per_task": tasks_payload,
        "random_choice_expected_accuracy": random_expected,
        "paired_outcomes": paired,
        "cluster_uncertainty": uncertainty,
        "official_subset_scoring": {
            "split": DATASET_SPLIT,
            "tasks": official_tasks,
            "macro_accuracy_over_selected_tasks": official_macro,
            "convention": "exact per-task accuracy from released BLINK evaluate.py; macro average over the three selected tasks",
            "adaptation": OFFICIAL_MATCHING_ADAPTATION,
            "predictions": official_predictions,
            "answers": official_answers,
        },
        "valid_response_rate": {
            "overall": _accuracy(evaluations)["valid_response_rate"],
            "visual": visual_all["valid_response_rate"],
            "text_only": text_all["valid_response_rate"],
        },
        "usage": {
            "input_tokens": token_stats,
            "output_tokens": output_token_stats,
            "latency_ms": latency_stats,
            "visual_token_count": _stats([float(item["visual_tokens"]) for item in evaluations if item.get("visual_tokens") is not None]),
        },
        "error_examples": error_rows,
        "complete_pairs": len(complete_samples),
    }


class SyntheticBlinkBackend:
    """Deterministic CPU stand-in used only for preflight; never evidence."""

    model_id = "synthetic-blink-preflight"
    backend_id = "SYNTHETIC_BLINK_PREFLIGHT"

    def __init__(self, bundle: Mapping[str, Any]) -> None:
        self.bundle = bundle
        self.answers = {str(request["candidate_hash"]): str(bundle["references"][str(request["sample_id"])]["answer"]) for request in bundle["requests"]}
        self.calls = 0
        self.image_calls = 0
        self.last_metadata: dict[str, Any] = {}

    def generate(self, request: ModelRequest):
        self.calls += 1
        if request.input_mode == "rgb":
            self.image_calls += 1
        answer = self.answers[request.candidate_hash]
        if request.input_mode == "text":
            labels = [f"({chr(65 + index)})" for index in range(len(request.available_actions))]
            text = next(label for label in labels if label != answer)
        else:
            text = answer
        self.last_metadata = {
            "synthetic": True,
            "input_tokens": 1,
            "output_tokens": 1,
            "latency_ms": 0.0,
            "image_seen": request.input_mode == "rgb",
            "visual_tokens": 0,
        }
        from ruleshift.agents.vlm_backend import ModelResponse

        return ModelResponse(
            text=text,
            input_tokens=1,
            output_tokens=1,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )


def run_experiment(backend: Any, bundle: Mapping[str, Any], output_root: Path, *, write: bool = True) -> dict[str, Any]:
    output_root = output_root.resolve()
    if write and (output_root / "run_summary.json").exists():
        raise FileExistsError(f"run summary already exists; refusing to spend requests again: {output_root}")
    if write:
        output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / "run" if write else output_root / "unused"
    if write:
        run_dir.mkdir(parents=True, exist_ok=True)
    request_handle = (run_dir / "requests.jsonl").open("w", encoding="utf-8") if write else None
    response_handle = (run_dir / "responses.jsonl").open("w", encoding="utf-8") if write else None
    evaluation_handle = (run_dir / "evaluations.jsonl").open("w", encoding="utf-8") if write else None
    evaluations: list[dict[str, Any]] = []
    started = time.perf_counter()
    technical_errors: list[dict[str, Any]] = []
    try:
        for request in bundle["requests"]:
            public_request = {key: value for key, value in request.items() if key != "answer"}
            if request_handle:
                request_handle.write(json.dumps(public_request, sort_keys=True) + "\n")
                request_handle.flush()
            model_request = make_model_request(bundle, request)
            call_started = time.perf_counter()
            try:
                response = backend.generate(model_request)
                error = None
            except Exception as exc:  # one attempt, no retry
                response = None
                error = f"{type(exc).__name__}: {exc}"
            call_latency_ms = (time.perf_counter() - call_started) * 1000.0
            metadata = dict(getattr(backend, "last_metadata", {}) or {})
            raw_text = str(response.text) if response is not None else ""
            if error is None:
                try:
                    parsed = parse_choice(raw_text, request["answer_labels"])
                    valid = True
                    parse_error = None
                except ValueError as exc:
                    parsed = None
                    valid = False
                    parse_error = str(exc)
            else:
                parsed = None
                valid = False
                parse_error = error
            reference = bundle["references"][str(request["sample_id"])]
            correct = bool(valid and parsed == reference["answer"])
            record = {
                "request_id": request["request_id"],
                "call_index": request["call_index"],
                "sample_id": request["sample_id"],
                "source_idx": request["source_idx"],
                "task": request["task"],
                "condition": request["condition"],
                "raw_text": raw_text,
                "parsed": parsed,
                "valid": valid,
                "correct": correct,
                "error": parse_error,
                "gold": reference["answer"],
                "input_tokens": getattr(response, "input_tokens", metadata.get("input_tokens")),
                "output_tokens": getattr(response, "output_tokens", metadata.get("output_tokens")),
                "latency_ms": getattr(response, "latency_ms", call_latency_ms),
                "visual_tokens": metadata.get("visual_tokens"),
                "metadata": metadata,
            }
            evaluations.append(record)
            if response_handle:
                response_handle.write(json.dumps({
                    "request_id": record["request_id"],
                    "raw_text": raw_text,
                    "parsed": parsed,
                    "valid": valid,
                    "error": parse_error,
                    "input_tokens": record["input_tokens"],
                    "output_tokens": record["output_tokens"],
                    "latency_ms": record["latency_ms"],
                    "metadata": metadata,
                }, sort_keys=True) + "\n")
                response_handle.flush()
            if evaluation_handle:
                evaluation_handle.write(json.dumps(record, sort_keys=True) + "\n")
                evaluation_handle.flush()
            if error is not None:
                technical_errors.append({"request_id": request["request_id"], "error": error})
            print(json.dumps({
                "call_index": request["call_index"],
                "request_id": request["request_id"],
                "condition": request["condition"],
                "valid": valid,
                "correct": correct,
                "raw_text": raw_text[:80],
            }, sort_keys=True), flush=True)
    finally:
        if request_handle:
            request_handle.close()
        if response_handle:
            response_handle.close()
        if evaluation_handle:
            evaluation_handle.close()

    scores = score_responses(bundle, evaluations)
    attempted = len(evaluations)
    visual_attempted = sum(1 for item in evaluations if item["condition"] == "visual")
    text_attempted = sum(1 for item in evaluations if item["condition"] == "text_only")
    if attempted == REQUEST_CAP and not technical_errors:
        status = "BLINK_REBASELINE_COMPLETED"
    elif attempted == REQUEST_CAP:
        status = "BLINK_REBASELINE_COMPLETED_WITH_BACKEND_ERRORS"
    else:
        status = "BLINK_REBASELINE_INCOMPLETE"
    summary = {
        "schema_version": "blink-rebaseline-run-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": status,
        "started_at": utc_now(),
        "finished_at": utc_now(),
        "runtime_seconds": time.perf_counter() - started,
        "request_accounting": {
            "attempted": attempted,
            "visual_attempted": visual_attempted,
            "text_only_attempted": text_attempted,
            "request_cap": REQUEST_CAP,
            "remaining": REQUEST_CAP - attempted,
            "automatic_retries": 0,
            "cache_hits": 0,
            "complete_pairs": scores["complete_pairs"],
        },
        "technical_errors": technical_errors,
        "backend": {
            "backend_id": getattr(backend, "backend_id", None),
            "model_id": getattr(backend, "model_id", None),
            "load_metadata": getattr(backend, "load_metadata", None),
            "quantization_audit": getattr(backend, "quantization_audit", None),
        },
        "results": scores,
    }
    if write:
        write_json(run_dir / "run_summary.json", summary)
        write_json(run_dir / "official_predictions.json", scores["official_subset_scoring"]["predictions"])
        write_json(run_dir / "official_answers.json", scores["official_subset_scoring"]["answers"])
        write_json(run_dir / "official_subset_scoring.json", {key: value for key, value in scores["official_subset_scoring"].items() if key not in ("predictions", "answers")})
        write_json(run_dir / "scores.json", scores)
        write_json(run_dir / "pairing.json", scores["paired_outcomes"])
        write_json(run_dir / "uncertainty.json", scores["cluster_uncertainty"])
    return summary


def preflight_bundle(root: Path) -> dict[str, Any]:
    bundle = load_bundle(root)
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    samples = bundle["samples"]
    requests = bundle["requests"]
    refs = bundle["references"]
    check("bundle_digest_present", bool(bundle["artifact_digest"]))
    check("sample_count_60", len(samples) == TOTAL_SAMPLES, len(samples))
    check("request_count_120", len(requests) == REQUEST_CAP, len(requests))
    check("task_counts_20_each", all(sum(1 for sample in samples.values() if sample["task"] == task) == SAMPLES_PER_TASK for task in TASKS))
    check("request_cap_respected", all(int(request["call_index"]) <= REQUEST_CAP for request in requests))
    check("request_indices_complete", sorted(int(request["call_index"]) for request in requests) == list(range(1, REQUEST_CAP + 1)))
    check("sample_ids_unique", len({str(sample["sample_id"]) for sample in samples.values()}) == TOTAL_SAMPLES)
    check("source_indices_unique", len({str(sample["source_idx"]) for sample in samples.values()}) == TOTAL_SAMPLES)
    check("one_visual_and_one_text_per_sample", all(
        sorted(request["condition"] for request in requests if request["sample_id"] == sample_id) == ["text_only", "visual"]
        for sample_id in samples
    ))
    check("paired_prompts_identical", all(
        len({request["prompt_sha256"] for request in requests if request["sample_id"] == sample_id}) == 1
        for sample_id in samples
    ))
    check("visual_requests_have_images", all(len(request["image_paths"]) >= 1 for request in requests if request["condition"] == "visual"))
    check("text_requests_have_no_images", all(not request["image_paths"] for request in requests if request["condition"] == "text_only"))
    check("visual_image_hashes_present", all(len(request["image_sha256s"]) == len(request["image_paths"]) for request in requests if request["condition"] == "visual"))
    check("image_hashes_verify", all(
        sha256_bytes((root / path).read_bytes()) == digest
        for sample in samples.values()
        for path, digest in zip((image["path"] for image in sample["images"]), sample["image_sha256s"])
    ))
    check("reference_answers_valid", all(ref["answer"] in choice_labels(int(ref["choice_count"])) for ref in refs.values()))
    check("prompt_has_answer_instruction", all(ANSWER_INSTRUCTION in request["prompt"] for request in requests))
    check("official_prompts_preserved", all(sample["official_prompt"] and sample["official_prompt_sha256"] for sample in samples.values()))
    check("labels_not_in_request_manifest", all("answer" not in request and "gold" not in request for request in requests))
    check("public_manifest_has_no_answers", all("answer" not in sample and "gold" not in sample for sample in samples.values()))
    check("cluster_ids_present", all(sample.get("image_cluster_id") for sample in samples.values()))
    check("dataset_revision_pinned", bundle["config"]["dataset_revision"] == DATASET_REVISION and bundle["config"]["dataset_id"] == DATASET_ID)
    check("model_revision_pinned", bundle["config"]["model_revision"] == MODEL_REVISION and bundle["config"]["model_id"] == MODEL_ID)
    check("max_new_tokens_frozen", bundle["config"]["max_new_tokens"] == MAX_NEW_TOKENS and all(request["max_new_tokens"] == MAX_NEW_TOKENS for request in requests))
    check("same_prompt_both_conditions", all(
        {request["prompt"] for request in requests if request["sample_id"] == sample_id}.__len__() == 1
        for sample_id in samples
    ))
    check("max_one_candidate_answer_instruction", all(ANSWER_INSTRUCTION in sample["model_prompt"] for sample in samples.values()))

    synthetic = SyntheticBlinkBackend(bundle)
    synthetic_summary = run_experiment(synthetic, bundle, root / "_synthetic_preflight", write=False)
    synthetic_results = synthetic_summary["results"]
    check("synthetic_attempts_120", synthetic_summary["request_accounting"]["attempted"] == REQUEST_CAP)
    check("synthetic_visual_accuracy", (synthetic_results["condition_results"]["visual"]["accuracy"] or 0.0) == 1.0)
    check("synthetic_text_accuracy", (synthetic_results["condition_results"]["text_only"]["accuracy"] or 0.0) == 0.0)
    check("synthetic_paired_difference", (synthetic_results["paired_outcomes"]["visual_minus_text_accuracy"] or 0.0) == 1.0)
    check("synthetic_calls_match", synthetic.calls == REQUEST_CAP and synthetic.image_calls == TOTAL_SAMPLES)

    failed = [item for item in checks if not item["passed"]]
    return {
        "schema_version": "blink-rebaseline-preflight-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "CPU_READY_FOR_KAGGLE" if not failed else "CPU_PREFLIGHT_FAILED",
        "check_count": len(checks),
        "passed_count": len(checks) - len(failed),
        "failed_checks": failed,
        "checks": checks,
        "artifact_digest": bundle["artifact_digest"],
        "synthetic_dry_run": {
            "status": synthetic_summary["status"],
            "attempted": synthetic_summary["request_accounting"]["attempted"],
            "visual_accuracy": synthetic_results["condition_results"]["visual"]["accuracy"],
            "text_accuracy": synthetic_results["condition_results"]["text_only"]["accuracy"],
            "paired_difference": synthetic_results["paired_outcomes"]["visual_minus_text_accuracy"],
        },
    }

