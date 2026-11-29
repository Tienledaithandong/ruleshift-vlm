"""CPU-only packet, prompts, and scoring for the P2 controlled pilot."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pyarrow.parquet as pq
from PIL import Image

EXPERIMENT_ID = "blink_representation_controlled_v1"
BRANCH = "research/blink-perception-programs"
TASKS = ("Object_Localization", "Semantic_Correspondence")
TASK_SHORT = {"Object_Localization": "ol", "Semantic_Correspondence": "sc"}
CONDITIONS = ("R0", "R1", "R2", "R3")
CONDITION_LABELS = {
    "R0": "text_only_no_image",
    "R1": "image_only",
    "R2": "image_plus_raw_tool_output",
    "R3": "image_plus_compact_perception_program",
}
SAMPLES_PER_TASK = 24
TOTAL_SAMPLES = 48
REQUESTS_PER_SAMPLE = 4
REQUEST_CAP = 192
MAX_NEW_TOKENS = 8
SAMPLING_SEED = "blink-representation-controlled-v1-2026-12-01"
BOOTSTRAP_SEED = 20261201
BOOTSTRAP_ITERATIONS = 10000
DATASET_ID = "BLINK-Benchmark/BLINK"
DATASET_REVISION = "a3666eb249237ba3d5eca8db21176cc47967e040"
DATASET_SPLIT = "validation"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MODEL_BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"
P2_REPO_REVISION = "887eb0b21ec8ba88954ce7624e26559e148f2336"
P2_REPO_FILE = "generate_perception_program.py"
P2_REPO_FILE_SHA256 = "651fb9ffe0fcfdbb48c77c2b52d8287ffd2c02fa6d1d25fec5d7d89101de3548"
PRIOR_EXPERIMENT = "blink_qwen7b_nf4_rebaseline_v1"
PRIOR_MANIFEST = Path("results") / PRIOR_EXPERIMENT / "request_manifest.json"
SCHEMA_VERSION = "blink-representation-controlled-packet-v1"
ANSWER_INSTRUCTION = (
    "Answer with exactly one option label in parentheses, for example (A). "
    "Do not include any other text."
)
SYSTEM_INSTRUCTION = (
    "You are an expert visual reasoning assistant. Answer the multiple-choice "
    "question using only the information provided. Do not rely on memorized "
    "answer patterns."
)
RAW_TOOL_INSTRUCTION = (
    "The final image is raw auxiliary output from a specialist perception "
    "tool. Use it as evidence when answering."
)
PP_INSTRUCTION = (
    "The following compact perception program is auxiliary output from a "
    "specialist perception tool. Use its values as evidence when answering."
)
BALANCE = {
    "Object_Localization": {"(A)": 12, "(B)": 12},
    "Semantic_Correspondence": {"(A)": 6, "(B)": 6, "(C)": 6, "(D)": 6},
}

OFFICIAL_NOTES = {
    "object-detection": (
        "Each item lists a detected object:\n"
        "    - p: detection id (running number starting from 1)\n"
        "    - c: bounding box coordinates [x0, y0, x1, y1]\n"
        "    - r: detection confidence score (0-1)\n"
        "    - b: object category label\n"
        "    Coordinates are normalized between (0, 0) in the upper left and (1000, 1000) in the bottom right.\n    "
    ),
    "semantic": (
        "Each item lists a target candidate and its similarity:\n"
        "    - p: which target point (\u0027A\u0027, \u0027B\u0027, \u0027C\u0027, \u0027D\u0027)\n"
        "    - c: target point coordinate [x, y] (pixel coordinates as provided normalized between (0, 0) in the upper left and (1000, 1000) in the bottom right)\n"
        "    - r: similarity score for each point (higher is better)\n    "
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def choice_labels(count: int) -> tuple[str, ...]:
    if count < 2 or count > 8:
        raise ValueError("unsupported option count: " + str(count))
    return tuple("(" + chr(65 + index) + ")" for index in range(count))


def _image_extension(payload: bytes) -> str:
    if payload.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    raise ValueError("unrecognized official image encoding")


class SelectionInfeasible(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceRow:
    task: str
    idx: str
    question: str
    official_prompt: str
    choices: tuple[str, ...]
    answer: str
    images: tuple[dict[str, Any], ...]
    image_hashes: tuple[str, ...]

    @property
    def image_cluster_key(self) -> str:
        return "|".join(sorted(self.image_hashes))


def load_source_rows(raw_root: Path) -> dict[str, list[SourceRow]]:
    out: dict[str, list[SourceRow]] = {}
    for task in TASKS:
        path = raw_root / task / "val-00000-of-00001.parquet"
        table = pq.read_table(path)
        rows: list[SourceRow] = []
        for row in table.to_pylist():
            entries: list[dict[str, Any]] = []
            hashes: list[str] = []
            for position in range(1, 5):
                value = row.get("image_" + str(position))
                if value is None:
                    continue
                payload = bytes(value["bytes"]) if isinstance(value, dict) else bytes(value)
                digest = sha256_bytes(payload)
                with Image.open(io.BytesIO(payload)) as image:
                    width, height = image.convert("RGB").size
                source_path = value.get("path", "image_" + str(position)) if isinstance(value, dict) else "image_" + str(position)
                entries.append({
                    "bytes": payload,
                    "sha256": digest,
                    "width": width,
                    "height": height,
                    "source_path": source_path,
                })
                hashes.append(digest)
            choices = tuple(str(choice) for choice in row["choices"])
            answer = str(row["answer"])
            if answer not in choice_labels(len(choices)):
                raise ValueError("unexpected answer for " + str(row["idx"]) + ": " + answer)
            rows.append(SourceRow(
                task=task,
                idx=str(row["idx"]),
                question=str(row["question"]),
                official_prompt=str(row["prompt"]).strip(),
                choices=choices,
                answer=answer,
                images=tuple(entries),
                image_hashes=tuple(hashes),
            ))
        out[task] = rows
    return out


def prior_exclusions(prior_manifest: Path) -> tuple[set[str], set[str]]:
    payload = json.loads(prior_manifest.read_text(encoding="utf-8"))
    requests = payload.get("requests", [])
    ids = {str(row["source_idx"]) for row in requests}
    hashes = {str(digest) for row in requests for digest in row.get("image_sha256s", [])}
    if not ids or not hashes:
        raise ValueError("prior manifest has no source IDs or image hashes")
    return ids, hashes


def cluster_rows(rows: Sequence[SourceRow]) -> dict[str, list[SourceRow]]:
    parent = {row.idx: row.idx for row in rows}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    by_hash: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for digest in row.image_hashes:
            by_hash[digest].append(row.idx)
    for ids in by_hash.values():
        for other in ids[1:]:
            union(ids[0], other)
    clusters: dict[str, list[SourceRow]] = defaultdict(list)
    for row in rows:
        clusters[find(row.idx)].append(row)
    return dict(clusters)


def _rank(task: str, idx: str) -> str:
    return sha256_text(SAMPLING_SEED + "|" + task + "|" + idx)


def select_samples(
    rows_by_task: Mapping[str, Sequence[SourceRow]],
    excluded_ids: set[str],
    excluded_hashes: set[str],
) -> tuple[list[SourceRow], dict[str, Any]]:
    candidates: list[SourceRow] = []
    exclusions = Counter()
    for task in TASKS:
        for row in rows_by_task[task]:
            if row.idx in excluded_ids:
                exclusions["prior_sample_id"] += 1
                continue
            if any(digest in excluded_hashes for digest in row.image_hashes):
                exclusions["prior_image_cluster"] += 1
                continue
            candidates.append(row)
    clusters = cluster_rows(candidates)
    cluster_members = {row.idx: members for members in clusters.values() for row in members}
    used_clusters: set[str] = set()
    selected: list[SourceRow] = []
    for task in TASKS:
        for label, quota in BALANCE[task].items():
            label_rows = [row for row in candidates if row.task == task and row.answer == label]
            label_rows.sort(key=lambda row: (_rank(task, row.idx), row.idx))
            chosen = 0
            for row in label_rows:
                cluster_key = row.image_cluster_key
                if cluster_key in used_clusters:
                    continue
                selected.append(row)
                used_clusters.add(cluster_key)
                chosen += 1
                if chosen == quota:
                    break
            if chosen != quota:
                raise SelectionInfeasible(
                    task + " " + label + ": needed " + str(quota) + ", found " + str(chosen) + " after exclusions"
                )
    if len(selected) != TOTAL_SAMPLES:
        raise SelectionInfeasible("selected " + str(len(selected)) + " samples, expected " + str(TOTAL_SAMPLES))
    selected.sort(key=lambda row: (TASKS.index(row.task), int(row.idx.rsplit("_", 1)[-1])))
    counters = Counter()
    ids: dict[str, str] = {}
    for row in selected:
        counters[row.task] += 1
        ids[row.idx] = "brc-" + TASK_SHORT[row.task] + "-" + str(counters[row.task]).zfill(2)
    audit = {
        "sampling_rule": (
            "Exclude every prior BLINK source ID and every candidate sharing an exact image-byte SHA-256 "
            "with a prior evaluated image; build exact-image connected components across both tasks; process "
            "labels in A,B,C,D order and take the lowest sha256(SEED|task|source_idx) candidate whose "
            "cluster is unused. Model outputs are never consulted."
        ),
        "sampling_seed": SAMPLING_SEED,
        "candidate_rows": len(candidates),
        "candidate_clusters": len(clusters),
        "candidate_cluster_sizes": dict(Counter(len(value) for value in clusters.values())),
        "candidate_label_counts": dict(Counter(row.answer for row in candidates)),
        "exclusion_counts": dict(exclusions),
        "selected_rows": len(selected),
        "selected_label_counts": dict(Counter(row.answer for row in selected)),
        "selected_task_counts": dict(Counter(row.task for row in selected)),
        "selected_cluster_count": len({row.image_cluster_key for row in selected}),
        "selected_cluster_sizes": dict(Counter(len(cluster_members[row.idx]) for row in selected)),
        "selected_clusters": {
            ids[row.idx]: {
                "cluster_id": "imgcluster-" + sha256_text(row.image_cluster_key)[:12],
                "size": len(cluster_members[row.idx]),
                "source_ids": sorted(item.idx for item in cluster_members[row.idx]),
            }
            for row in selected
        },
        "sample_ids": {row.idx: ids[row.idx] for row in selected},
    }
    return selected, audit


def emit_object_detection_pp(detections: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, Any]]:
    items = []
    for index, detection in enumerate(detections, start=1):
        bbox = detection["bbox"]
        if len(bbox) != 4:
            raise ValueError("bbox must be [x0, y0, x1, y1]")
        items.append({
            "p": int(index),
            "c": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
            "r": float(detection["confidence"]),
            "b": str(detection["label"]),
        })
    program = {
        "modality": "object-detection",
        "granularity": "bounding-box",
        "items": items,
        "relations": [],
        "note": OFFICIAL_NOTES["object-detection"],
    }
    header = [
        "<perceptionprogram>",
        "modality: object-detection",
        "granularity: bounding-box",
        "note: \"" + OFFICIAL_NOTES["object-detection"].strip() + "\"",
        "items:",
    ]
    item_lines: list[str] = []
    for item in items:
        item_lines.append("  - p: " + str(item["p"]))
        item_lines.append("    c: [" + str(item["c"][0]) + ", " + str(item["c"][1]) + ", " + str(item["c"][2]) + ", " + str(item["c"][3]) + "]")
        item_lines.append("    r: " + format(item["r"], ".4f"))
        item_lines.append("    b: \"" + item["b"] + "\"")
    return "\n".join(header + item_lines + ["</perceptionprogram>"]), program


def emit_semantic_pp(scores: Mapping[str, float], tgt_coords: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    if len(tgt_coords) == 8 and all(isinstance(value, (int, float)) for value in tgt_coords):
        pairs = [[int(tgt_coords[index]), int(tgt_coords[index + 1])] for index in range(0, 8, 2)]
    else:
        if len(tgt_coords) != 4 or any(len(pair) != 2 for pair in tgt_coords):
            raise ValueError("tgt_coords must be four [x,y] pairs or eight integers")
        pairs = [[int(pair[0]), int(pair[1])] for pair in tgt_coords]
    items = []
    for index, letter in enumerate(("A", "B", "C", "D")):
        score = float(scores.get("(" + letter + ")", scores.get(letter, 0.0)))
        items.append({"p": letter, "c": pairs[index], "r": score})
    program = {
        "modality": "semantic",
        "granularity": "point",
        "items": items,
        "relations": [],
        "note": OFFICIAL_NOTES["semantic"],
    }
    header = [
        "<perceptionprogram>",
        "modality: semantic",
        "granularity: point",
        "note: \"" + OFFICIAL_NOTES["semantic"].strip() + "\"",
        "items:",
    ]
    item_lines: list[str] = []
    for item in items:
        item_lines.append("  - p: " + json.dumps(item["p"]))
        item_lines.append("    c: [" + str(item["c"][0]) + ", " + str(item["c"][1]) + "]")
        item_lines.append("    r: " + format(item["r"], ".6f"))
    return "\n".join(header + item_lines + ["</perceptionprogram>"]), program


def build_perception_program(record: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    task = record["task"]
    if task == "Object_Localization":
        return emit_object_detection_pp(record["detections"])
    if task == "Semantic_Correspondence":
        return emit_semantic_pp(record["scores"], record["tgt_coords"])
    raise ValueError("unsupported task: " + str(task))


def render_prompt(sample: Mapping[str, Any], condition: str, perception_program: str | None = None) -> str:
    parts = [SYSTEM_INSTRUCTION, sample["official_prompt"]]
    if condition == "R2":
        parts.append(RAW_TOOL_INSTRUCTION)
    elif condition == "R3":
        if not perception_program:
            raise ValueError("R3 requires a perception program")
        parts.extend([PP_INSTRUCTION, perception_program])
    elif condition not in ("R0", "R1"):
        raise ValueError("unsupported condition: " + str(condition))
    parts.append(ANSWER_INSTRUCTION)
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def _safe_image_name(source_path: str, digest: str) -> str:
    suffix = Path(source_path).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        suffix = ".jpg"
    return digest[:16] + suffix


def _sample_image_records(row: SourceRow, base: Path) -> list[dict[str, Any]]:
    records = []
    for image in row.images:
        records.append({
            "path": (base / _safe_image_name(str(image["source_path"]), str(image["sha256"]))).as_posix(),
            "sha256": image["sha256"],
            "width": image["width"],
            "height": image["height"],
        })
    return records


def parse_choice(text: str, labels: Sequence[str]) -> dict[str, Any]:
    allowed = {label for label in labels}
    stripped = text.strip()
    strict = re.fullmatch(r"\(([A-H])\)", stripped)
    if strict and "(" + strict.group(1) + ")" in allowed:
        return {"label": "(" + strict.group(1) + ")", "valid": True, "parse_mode": "strict", "strict_format": True}
    matches = re.findall(r"\(([A-H])\)", text)
    if matches and "(" + matches[-1] + ")" in allowed:
        return {"label": "(" + matches[-1] + ")", "valid": True, "parse_mode": "official_last_label", "strict_format": False}
    return {"label": None, "valid": False, "parse_mode": "invalid", "strict_format": False}


def score_predictions(
    payloads: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    reference_by_id = {row["sample_id"]: row for row in references}
    response_by_id = {row["request_id"]: row for row in responses}
    rows = []
    for payload in payloads:
        sample = reference_by_id[payload["sample_id"]]
        response = response_by_id.get(payload["request_id"])
        labels = choice_labels(len(sample["choices"]))
        parsed = parse_choice(str(response["text"]) if response else "", labels)
        rows.append({
            "request_id": payload["request_id"],
            "sample_id": payload["sample_id"],
            "task": payload["task"],
            "condition": payload["condition"],
            "answer": sample["answer"],
            "prediction": parsed["label"],
            "valid": parsed["valid"],
            "parse_mode": parsed["parse_mode"],
            "strict_format": parsed["strict_format"],
            "correct": parsed["valid"] and parsed["label"] == sample["answer"],
        })
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    summaries = {}
    for condition, condition_rows in by_condition.items():
        summaries[condition] = {
            "n": len(condition_rows),
            "correct": sum(row["correct"] for row in condition_rows),
            "accuracy": sum(row["correct"] for row in condition_rows) / len(condition_rows) if condition_rows else None,
            "invalid": sum(not row["valid"] for row in condition_rows),
            "strict_format": sum(row["strict_format"] for row in condition_rows),
            "parse_modes": dict(Counter(row["parse_mode"] for row in condition_rows)),
            "prediction_counts": dict(Counter(row["prediction"] for row in condition_rows)),
            "task_accuracy": {
                task: sum(row["correct"] for row in condition_rows if row["task"] == task) / sum(1 for row in condition_rows if row["task"] == task)
                for task in TASKS if any(row["task"] == task for row in condition_rows)
            },
        }
    primary = paired_mcnemar(rows, "R2", "R3", bootstrap_iterations=bootstrap_iterations)
    secondary = {}
    for left, right in (("R0", "R1"), ("R1", "R2"), ("R1", "R3")):
        secondary[left + "_vs_" + right] = paired_mcnemar(rows, left, right, bootstrap_iterations=bootstrap_iterations)
    return {
        "schema_version": "blink-representation-controlled-scores-v1",
        "conditions": summaries,
        "primary_R2_vs_R3": primary,
        "secondary": secondary,
        "rows": rows,
    }


def paired_mcnemar(
    rows: Sequence[Mapping[str, Any]],
    left: str,
    right: str,
    *,
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    left_rows = {row["sample_id"]: row for row in rows if row["condition"] == left}
    right_rows = {row["sample_id"]: row for row in rows if row["condition"] == right}
    pairs = []
    for sample_id in sorted(set(left_rows) & set(right_rows)):
        pairs.append({
            "sample_id": sample_id,
            "task": left_rows[sample_id]["task"],
            "left": int(left_rows[sample_id]["correct"]),
            "right": int(right_rows[sample_id]["correct"]),
        })
    b = sum(1 for pair in pairs if pair["left"] == 1 and pair["right"] == 0)
    c = sum(1 for pair in pairs if pair["left"] == 0 and pair["right"] == 1)
    both = sum(1 for pair in pairs if pair["left"] == 1 and pair["right"] == 1)
    neither = sum(1 for pair in pairs if pair["left"] == 0 and pair["right"] == 0)
    n = b + c
    p_value = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, index) for index in range(0, min(b, c) + 1)) / (2 ** n))
    rng = random.Random(BOOTSTRAP_SEED)
    diffs = []
    for _ in range(bootstrap_iterations):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        if not sample:
            continue
        diffs.append(sum(pair["right"] - pair["left"] for pair in sample) / len(sample))
    diffs.sort()
    ci = (None, None) if not diffs else (diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))])
    return {
        "left": left,
        "right": right,
        "paired_samples": len(pairs),
        "left_accuracy": sum(pair["left"] for pair in pairs) / len(pairs) if pairs else None,
        "right_accuracy": sum(pair["right"] for pair in pairs) / len(pairs) if pairs else None,
        "right_minus_left": (sum(pair["right"] - pair["left"] for pair in pairs) / len(pairs)) if pairs else None,
        "transitions": {"both_correct": both, "left_only": b, "right_only": c, "neither_correct": neither},
        "mcnemar_exact_p": p_value,
        "cluster_bootstrap_ci95": list(ci),
        "bootstrap_iterations": bootstrap_iterations,
    }


def _choice_labels_for_row(row: SourceRow) -> tuple[str, ...]:
    return choice_labels(len(row.choices))


def _accuracy(rows: list[SourceRow], label: str) -> float | None:
    if not rows:
        return None
    return sum(1 for row in rows if row.answer == label) / len(rows)


def _tool_only_semantic(record: dict[str, Any]) -> dict[str, Any]:
    candidates = record.get("candidates")
    scored: list[tuple[str, float]] = []
    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            identifier = str(candidate.get("id", "")).strip().upper()
            score = candidate.get("score", candidate.get("similarity"))
            if identifier in {"A", "B", "C", "D"} and isinstance(score, (int, float)):
                scored.append((identifier, float(score)))
    if not scored:
        return {"status": "NOT_ESTIMABLE", "reason": "no candidate scores in tool record"}
    best = max(scored, key=lambda item: (item[1], -ord(item[0][0]) if item[0] else 0))
    label = "(" + best[0] + ")"
    return {"status": "ESTIMABLE", "predicted": label, "score": best[1], "candidate_count": len(scored)}


def baseline_report(
    selected_rows: list[SourceRow],
    candidate_rows: list[SourceRow],
    tool_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic non-VLM baselines and a tool-only readout.

    The task-prior policy uses only labels from non-selected candidate rows.
    It never uses a selected-sample answer. Tool-only scoring uses one record
    per sample and is reported per task; Object Localization is not estimable
    without candidate-box annotations.
    """
    selected_ids = {row.idx for row in selected_rows}
    nonselected = [row for row in candidate_rows if row.idx not in selected_ids]
    records = tool_records or {}
    tasks: dict[str, Any] = {}
    for task in TASKS:
        selected = [row for row in selected_rows if row.task == task]
        pool = [row for row in nonselected if row.task == task]
        label_space = sorted({label for row in selected + pool for label in _choice_labels_for_row(row)})
        if not selected or not label_space:
            continue
        counts = {label: sum(1 for row in pool if row.answer == label) for label in label_space}
        modal = max(label_space, key=lambda label: counts[label])
        uniform = sum(1.0 / len(row.choices) for row in selected) / len(selected)
        always = {label: _accuracy(selected, label) for label in label_space}
        prior_correct = sum(1 for row in selected if row.answer == modal)
        tools: list[tuple[SourceRow, dict[str, Any]]] = []
        for row in selected:
            record = records.get(row.idx)
            if record is None:
                continue
            if task == "Semantic_Correspondence":
                tools.append((row, _tool_only_semantic(record)))
            else:
                tools.append((row, {"status": "NOT_ESTIMABLE", "reason": "candidate-box annotations unavailable"}))
        estimable = [(row, item) for row, item in tools if item["status"] == "ESTIMABLE"]
        tool_correct = sum(1 for row, item in estimable if item.get("predicted") == row.answer)
        tasks[task] = {
            "samples": len(selected),
            "pool_rows": len(pool),
            "pool_label_counts": counts,
            "uniform_random_expected_accuracy": uniform,
            "always_label_accuracy": always,
            "task_prior_label": modal,
            "task_prior_correct": prior_correct,
            "task_prior_accuracy": prior_correct / len(selected),
            "tool_only_status": "PENDING_TOOL_STAGE" if not tool_records else ("PARTIAL" if len(estimable) < len(selected) else "ESTIMABLE"),
            "tool_only_correct": tool_correct if estimable else None,
            "tool_only_accuracy": (tool_correct / len(selected)) if estimable else None,
            "tool_only_covered": len(estimable),
        }
    overall = {
        "samples": len(selected_rows),
        "uniform_random_expected_accuracy": (sum(1.0 / len(row.choices) for row in selected_rows) / len(selected_rows)) if selected_rows else None,
        "always_label_accuracy": {label: _accuracy(selected_rows, label) for label in ("(A)", "(B)", "(C)", "(D)")},
        "task_prior_correct": sum(tasks[task]["task_prior_correct"] for task in tasks),
        "task_prior_accuracy": (sum(tasks[task]["task_prior_correct"] for task in tasks) / len(selected_rows)) if selected_rows else None,
    }
    return {
        "schema_version": "blink-representation-controlled-baselines-v1",
        "note": "Non-VLM baselines. Tool-only is task-specific and may be NOT_ESTIMABLE.",
        "selected_label_counts": {label: sum(1 for row in selected_rows if row.answer == label) for label in ("(A)", "(B)", "(C)", "(D)")},
        "tasks": tasks,
        "overall": overall,
    }


def load_packet(packet_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    public = json.loads((packet_root / "public_manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((packet_root / "reference_manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((packet_root / "request_plan.json").read_text(encoding="utf-8"))
    return public, reference, plan


def verify_checksums(packet_root: Path) -> dict[str, Any]:
    checksum_path = packet_root / "checksums.sha256"
    lines = [line for line in checksum_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = []
    mismatched = []
    for line in lines:
        digest, relative = line.split("  ", 1)
        path = packet_root / relative
        if not path.exists():
            missing.append(relative)
        elif sha256_file(path) != digest:
            mismatched.append(relative)
    return {"checked": len(lines), "missing": missing, "mismatched": mismatched, "ok": not missing and not mismatched}


def preflight_packet(packet_root: Path) -> dict[str, Any]:
    public, reference, plan = load_packet(packet_root)
    checks = {}
    checks["sample_count_48"] = len(public["samples"]) == TOTAL_SAMPLES
    checks["task_counts_24_each"] = public["task_counts"] == {"Object_Localization": 24, "Semantic_Correspondence": 24}
    expected_answers = {"Object_Localization": {"(A)": 12, "(B)": 12}, "Semantic_Correspondence": {"(A)": 6, "(B)": 6, "(C)": 6, "(D)": 6}}
    actual_answers = {task: {label: sum(1 for row in reference["samples"] if row["task"] == task and row["answer"] == label) for label in expected_answers[task]} for task in TASKS}
    checks["answer_balance_exact"] = actual_answers == expected_answers
    checks["answer_counts_recorded"] = reference["answer_counts"] == {"(A)": 18, "(B)": 18, "(C)": 6, "(D)": 6}
    checks["request_plan_192"] = plan["planned_requests"] == REQUEST_CAP and len(plan["requests"]) == REQUEST_CAP
    checks["zero_executed"] = plan["executed_requests"] == 0 and all(not row["executed"] for row in plan["requests"])
    checks["four_conditions"] = set(plan["conditions"]) == set(CONDITIONS)
    checks["sample_condition_cross_product"] = len({(row["sample_id"], row["condition"]) for row in plan["requests"]}) == REQUEST_CAP
    checks["no_labels_in_public"] = not any("answer" in key.lower() for sample in public["samples"] for key in sample)
    checks["no_labels_in_plan"] = not any("answer" in key.lower() for request in plan["requests"] for key in request)
    checks["all_public_images_exist"] = all((packet_root / path).exists() for sample in public["samples"] for path in sample["image_paths"])
    checks["all_hashes_match"] = all(sha256_file(packet_root / path) == digest for sample in public["samples"] for path, digest in zip(sample["image_paths"], sample["image_sha256s"]))
    checks["unique_clusters"] = len({sample["image_cluster_id"] for sample in public["samples"]}) == TOTAL_SAMPLES
    checks["checksums_ok"] = verify_checksums(packet_root)["ok"]
    synthetic_path = packet_root / "synthetic" / "request_payloads.jsonl"
    synthetic_payloads = [json.loads(line) for line in synthetic_path.read_text(encoding="utf-8").splitlines() if line.strip()] if synthetic_path.exists() else []
    checks["synthetic_192_payloads"] = len(synthetic_payloads) == REQUEST_CAP
    by_request = {row["request_id"]: row for row in synthetic_payloads}
    pair_ok = True
    for request in plan["requests"]:
        if request["condition"] != "R2":
            continue
        r2 = by_request.get(request["request_id"])
        r3 = by_request.get(request["request_id"].replace("-r2", "-r3"))
        if not r2 or not r3 or r2.get("tool_record_sha256") != r3.get("tool_record_sha256"):
            pair_ok = False
            break
    checks["synthetic_r2_r3_same_tool_record"] = pair_ok
    return {
        "schema_version": "blink-representation-controlled-preflight-v1",
        "checks": checks,
        "ok": all(checks.values()),
        "expected_answers": expected_answers,
        "actual_answers": actual_answers,
        "checksums": verify_checksums(packet_root),
    }
