"""Build the proposed 72-row compact-cue request manifest from the frozen G1 packet.

This script never executes a VLM request. It selects the already-frozen R0,
R1, and R3 rows, verifies every prompt/image/payload hash against the parent
G1 manifest, and writes a new immutable proposed manifest with no scored-request
authorization. R2 is deliberately excluded because it failed the G2 technical
gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "blink_sc_compact_cue_utility_v1"
PARENT_EXPERIMENT_ID = "blink_representation_controlled_sc_only_v1"
SOURCE_MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
APPROVED_ANNOTATION_SHA256 = "f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c"
POSITION_PLAN_SHA256 = "a1c51796bfc34012ba16de7af1a8386cffed5d79871395d6740da517bebcfa7c"
CONDITIONS = ("R0", "R1", "R3")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R3": 2}
REQUEST_CAP = 72
MODEL = {
    "id": "Qwen/Qwen2.5-VL-7B-Instruct",
    "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "backend_id": "TRANSFORMERS_FROZEN_QWEN25_VL_NF4",
}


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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_parent_row(packet: Path, row: dict) -> None:
    require(row["condition"] in CONDITIONS, f"unexpected condition: {row['condition']}")
    require(row["executed"] is False, f"parent row already executed: {row['request_id']}")
    require(row["request_id"] == f"{row['sample_id']}-{row['condition'].lower()}", f"bad request id: {row['request_id']}")
    require(row["max_new_tokens"] == 8, f"generation setting changed: {row['request_id']}")
    expected_payload = {key: value for key, value in row.items() if key != "payload_sha256"}
    require(hashlib.sha256(canonical_bytes(expected_payload)).hexdigest() == row["payload_sha256"],
            f"parent payload hash mismatch: {row['request_id']}")
    require(sha256_text(row["prompt"]) == row["prompt_sha256"],
            f"parent prompt hash mismatch: {row['request_id']}")
    require(len(row["image_paths"]) == EXPECTED_IMAGES[row["condition"]],
            f"image count changed: {row['request_id']}")
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    out = args.out.resolve()
    source_manifest_path = packet / "request_manifest.json"
    require(sha256_file(source_manifest_path) == SOURCE_MANIFEST_SHA256, "parent request manifest changed")
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    require(source.get("request_cap") == 96 and len(source.get("requests", [])) == 96,
            "parent manifest is not the frozen 96-row manifest")
    approved_path = ROOT / "results/g1_annotations/approved/sc_points_reviewed.json"
    require(sha256_file(approved_path) == APPROVED_ANNOTATION_SHA256, "approved annotation changed")
    position_path = ROOT / "results/blink_representation_controlled_sc_only_v1/request_plan_position_only.json"
    require(sha256_file(position_path) == POSITION_PLAN_SHA256, "frozen position plan changed")

    selected = []
    for row in source["requests"]:
        if row["condition"] in CONDITIONS:
            verify_parent_row(packet, row)
            selected.append(json.loads(json.dumps(row)))
    require(len(selected) == REQUEST_CAP, f"expected {REQUEST_CAP} retained rows, got {len(selected)}")
    sample_ids = []
    by_condition = {condition: [] for condition in CONDITIONS}
    for row in selected:
        by_condition[row["condition"]].append(row["sample_id"])
        if row["sample_id"] not in sample_ids:
            sample_ids.append(row["sample_id"])
    require(len(sample_ids) == 24, f"expected 24 samples, got {len(sample_ids)}")
    for condition in CONDITIONS:
        require(by_condition[condition] == sample_ids, f"{condition} does not cover the frozen sample order exactly")
    require([(row["sample_id"], row["condition"]) for row in selected] ==
            [(sample, condition) for sample in sample_ids for condition in CONDITIONS],
            "retained rows are not in frozen sample-major R0/R1/R3 order")

    rows_sha = hashlib.sha256(canonical_bytes(selected)).hexdigest()
    manifest = {
        "schema_version": "blink-sc-compact-cue-proposed-requests-v1",
        "experiment_id": EXPERIMENT_ID,
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "parent_request_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "approved_annotation_sha256": APPROVED_ANNOTATION_SHA256,
        "frozen_position_plan_sha256": POSITION_PLAN_SHA256,
        "model": MODEL,
        "conditions": list(CONDITIONS),
        "excluded_conditions": {"R2": "removed: three-image workload failed the G2 technical feasibility gate"},
        "samples": len(sample_ids),
        "request_cap": REQUEST_CAP,
        "authorized_scored_requests": 0,
        "executable": False,
        "execution_status": "PENDING_TECHNICAL_FEASIBILITY_AND_SEPARATE_SCIENTIFIC_AUTHORIZATION",
        "rows_sha256": rows_sha,
        "sample_ids": sample_ids,
        "requests": selected,
    }
    out.mkdir(parents=True, exist_ok=True)
    proposed_path = out / "request_manifest.proposed.json"
    proposed_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    (out / "request_manifest.proposed.sha256").write_text(
        sha256_file(proposed_path) + "  request_manifest.proposed.json\n", encoding="utf-8"
    )
    lineage = {
        "experiment_id": EXPERIMENT_ID,
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "parent_packet": "results/blink_representation_controlled_sc_only_v1/g1_dift_final",
        "parent_request_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "approved_annotation_sha256": APPROVED_ANNOTATION_SHA256,
        "frozen_position_plan_sha256": POSITION_PLAN_SHA256,
        "conditions": list(CONDITIONS),
        "excluded_condition": "R2",
        "excluded_reason": "three-image workload failed the G2 technical feasibility gate",
        "samples": sample_ids,
        "request_count": len(selected),
        "rows_sha256": rows_sha,
        "proposed_manifest_sha256": sha256_file(proposed_path),
        "dift_tool_only_baseline": {"correct": 14, "n": 24, "accuracy": 14 / 24, "rerun": False},
        "scientific_status": "PROPOSED_DEVELOPMENT_EXPERIMENT_NOT_AUTHORIZED",
    }
    (out / "lineage.json").write_text(json.dumps(lineage, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "requests": len(selected), "samples": len(sample_ids),
                      "proposed_manifest_sha256": lineage["proposed_manifest_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
