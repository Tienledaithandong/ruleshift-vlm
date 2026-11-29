
"""SC-only annotation integrity gate.

The gate is intentionally closed unless a human reviewer exported the reviewed
file with reviewer identity, UTC timestamp, all five point assertions per
sample, and an explicit approval flag. This script never sets those fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / "blink_representation_controlled_v1"
DEFAULT = ROOT / "results" / "g1_annotations" / "sc_points.json"
OUT = ROOT / "results" / "g1_annotations" / "sc_preflight.json"
FORBIDDEN = {"answer", "correct_answer", "explanation", "gold", "oracle", "choice_label"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bad_keys(value):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in FORBIDDEN:
                found.append(str(key))
            found.extend(bad_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(bad_keys(item))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=DEFAULT)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    public = json.loads((PACKET / "public_manifest.json").read_text(encoding="utf-8"))
    frozen = {row["sample_id"]: row for row in public["samples"] if row["task"] == "Semantic_Correspondence"}
    samples = data.get("samples", [])
    review = data.get("review", {})

    check("sc_count_24", len(samples) == 24, len(samples))
    check("sc_ids_exact", {s.get("sample_id") for s in samples} == set(frozen))
    check("review_scope", review.get("scope") == "Semantic_Correspondence", review.get("scope"))
    check("review_approved", review.get("approved") is True, review.get("approved"))
    check("review_all_samples", review.get("all_samples_reviewed") is True, review.get("all_samples_reviewed"))
    check("review_no_answers", review.get("correct_answers_shown") is False)
    check("review_no_tool_predictions", review.get("tool_predictions_shown") is False)
    check("review_interface_version", review.get("interface_version") == "sc-review-v2", review.get("interface_version"))
    reviewer = review.get("reviewer")
    check("reviewer_present", isinstance(reviewer, str) and len(reviewer.strip()) >= 2, reviewer)
    stamp = review.get("reviewed_at_utc")
    parsed = None
    try:
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")) if stamp else None
    except ValueError:
        parsed = None
    check("reviewed_at_iso_utc", parsed is not None and parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed), stamp)

    for row in samples:
        sid = row.get("sample_id", "MISSING")
        check(f"{sid}_frozen_id", sid in frozen)
        check(f"{sid}_human_reviewed", row.get("human_reviewed") is True)
        check(f"{sid}_status", row.get("status") == "human_reviewed", row.get("status"))
        checks_map = row.get("point_checks", {})
        check(f"{sid}_five_point_checks", set(checks_map) == set("ABCD") | {"REF"} and all(v is True for v in checks_map.values()), checks_map)
        source = ROOT / str(row.get("source_image", ""))
        target = ROOT / str(row.get("target_image", ""))
        check(f"{sid}_source_hash", source.is_file() and sha(source) == row.get("source_image_sha256"))
        check(f"{sid}_target_hash", target.is_file() and sha(target) == row.get("target_image_sha256"))
        try:
            source_size = Image.open(source).size
            target_size = Image.open(target).size
        except (OSError, ValueError):
            source_size = target_size = None
        check(f"{sid}_dimensions", source_size == (row.get("source_width"), row.get("source_height")) and target_size == (row.get("target_width"), row.get("target_height")), (source_size, target_size))
        ref = row.get("source_ref", {})
        cands = row.get("target_candidates", {})
        check(f"{sid}_ref_bounds", 0 <= ref.get("x", -1) < row.get("source_width", 0) and 0 <= ref.get("y", -1) < row.get("source_height", 0), ref)
        check(f"{sid}_four_candidates", set(cands) == set("ABCD"))
        check(f"{sid}_candidate_bounds", all(0 <= p.get("x", -1) < row.get("target_width", 0) and 0 <= p.get("y", -1) < row.get("target_height", 0) for p in cands.values()))
        check(f"{sid}_candidate_unique", len({(p.get("x"), p.get("y")) for p in cands.values()}) == 4)
        check(f"{sid}_unresolved_false", row.get("is_unresolved") is False)
        check(f"{sid}_no_answer_keys", not bad_keys({k: v for k, v in row.items() if k not in {"human_reviewed"}}), bad_keys(row))

    passed = all(c["ok"] for c in checks)
    report = {
        "schema_version": "g1-sc-annotation-preflight-v1",
        "status": "PASS" if passed else "BLOCKED_PENDING_HUMAN_REVIEW",
        "annotation_file": str(args.annotations.relative_to(ROOT)) if args.annotations.is_absolute() else str(args.annotations),
        "annotation_sha256": sha(args.annotations),
        "checks_passed": sum(c["ok"] for c in checks),
        "checks_total": len(checks),
        "human_reviewer": reviewer if isinstance(reviewer, str) else None,
        "reviewed_at_utc": stamp if isinstance(stamp, str) else None,
        "marker_identity_verification": "human_asserted_five_point_checks",
        "ol_dependency": "none",
        "checks": checks,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for c in checks:
        if not c["ok"]:
            print("FAIL", c["name"], c["detail"])
    print(report["status"], f"{report['checks_passed']}/{report['checks_total']}")
    if args.strict and not passed:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
