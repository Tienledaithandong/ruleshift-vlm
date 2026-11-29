
"""CPU-only integrity preflight for the G1 manual geometry files.

This does not approve annotations. It verifies that unresolved suggestions are
not silently treated as frozen geometry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "results" / "g1_annotations"
PACKET = ROOT / "results" / "blink_representation_controlled_v1"
FORBIDDEN = {"answer", "correct", "correct_answer", "explanation", "gold", "oracle"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_keys(value, found):
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in FORBIDDEN:
                found.append(str(key))
            walk_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            walk_keys(item, found)


def main() -> int:
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    sc = json.loads((ANN / "sc_points.json").read_text(encoding="utf-8"))
    ol = json.loads((ANN / "ol_candidate_boxes.json").read_text(encoding="utf-8"))
    manifest = json.loads((ANN / "annotation_manifest.json").read_text(encoding="utf-8"))
    public = json.loads((PACKET / "public_manifest.json").read_text(encoding="utf-8"))
    ids = {row["sample_id"]: row for row in public["samples"]}

    check("sc_count_24", sc["count"] == 24 and len(sc["samples"]) == 24, sc["count"])
    check("ol_count_24", ol["count"] == 24 and len(ol["samples"]) == 24, ol["count"])
    check("ids_match_packet", {r["sample_id"] for r in sc["samples"]} | {r["sample_id"] for r in ol["samples"]} == set(ids))
    check("task_counts", sum(r["task"] == "Semantic_Correspondence" for r in sc["samples"]) == 24 and sum(r["task"] == "Object_Localization" for r in ol["samples"]) == 24)

    for row in sc["samples"]:
        source = ROOT / row["source_image"]
        target = ROOT / row["target_image"]
        check(f"{row['sample_id']}_source_hash", sha(source) == row["source_image_sha256"])
        check(f"{row['sample_id']}_target_hash", sha(target) == row["target_image_sha256"])
        points = [row["source_ref"], *row["target_candidates"].values()]
        check(f"{row['sample_id']}_points_in_bounds", all(0 <= p["x"] < row["source_width"] and 0 <= p["y"] < row["source_height"] for p in [row["source_ref"]]) and all(0 <= p["x"] < row["target_width"] and 0 <= p["y"] < row["target_height"] for p in row["target_candidates"].values()))
        check(f"{row['sample_id']}_four_candidates", set(row["target_candidates"]) == set("ABCD"))
        check(f"{row['sample_id']}_candidate_uniqueness", len({(p['x'], p['y']) for p in row['target_candidates'].values()}) == 4)

    for row in ol["samples"]:
        image = ROOT / row["image"]
        check(f"{row['sample_id']}_image_hash", sha(image) == row["image_sha256"])
        for lab in ("A", "B"):
            box = row["candidate_boxes"].get(lab)
            ok = bool(box) and 0 <= box["x1"] < box["x2"] <= row["width"] and 0 <= box["y1"] < box["y2"] <= row["height"]
            check(f"{row['sample_id']}_{lab}_box_bounds", ok, box)

    found = []
    walk_keys(sc, found)
    walk_keys(ol, found)
    check("no_answer_keys", not found, sorted(set(found)))

    check("manifest_sc_hash", manifest["sc"]["sha256"] == sha(ANN / "sc_points.json"))
    check("manifest_ol_hash", manifest["ol"]["sha256"] == sha(ANN / "ol_candidate_boxes.json"))
    check("manifest_interface_hash", manifest["review_interface"]["sha256"] == sha(ANN / "review.html"))
    check("ol_unresolved_flagged", manifest["ol"]["unresolved"] == 24 == sum(r["status"].startswith("unresolved") for r in ol["samples"]))
    check("human_gate_closed", manifest["human_review"]["approved_for_tool_execution"] is False)
    check("no_gpu_run_recorded", not (ANN / "gpu_run.json").exists())

    report = {
        "schema_version": "g1-annotation-preflight-v1",
        "status": "BLOCKED_PENDING_HUMAN_REVIEW" if not manifest["human_review"]["approved_for_tool_execution"] else "APPROVED",
        "checks_passed": sum(c["ok"] for c in checks),
        "checks_total": len(checks),
        "checks": checks,
    }
    (ANN / "preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for c in checks:
        if not c["ok"]:
            print("FAIL", c["name"], c["detail"])
    print(report["status"], f"{report['checks_passed']}/{report['checks_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
