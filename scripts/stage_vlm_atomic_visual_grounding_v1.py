"""Stage the private source and Kaggle upload for the atomic visual run."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "kaggle_stage" / "vlm_atomic_visual_grounding_v1_source"
UPLOAD = ROOT / "kaggle_stage" / "vlm_atomic_visual_grounding_v1_upload"
EXPERIMENT = "vlm_atomic_visual_grounding_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_tree(source: Path, target: Path, *, ignore=None) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=ignore)


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    copy_tree(
        ROOT / "src" / "ruleshift",
        STAGE / "src" / "ruleshift",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    copy_tree(ROOT / "configs", STAGE / "configs")
    (STAGE / "scripts").mkdir(parents=True)
    for name in (
        "build_vlm_atomic_visual_grounding_v1.py",
        "preflight_vlm_atomic_visual_grounding_v1.py",
        "run_vlm_atomic_visual_grounding_v1.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, STAGE / "scripts" / name)
    (STAGE / "docs").mkdir(parents=True)
    shutil.copy2(
        ROOT / "docs" / "ATOMIC_VISUAL_GROUNDING_PROTOCOL.md",
        STAGE / "docs" / "ATOMIC_VISUAL_GROUNDING_PROTOCOL.md",
    )
    packet_target = STAGE / "results" / EXPERIMENT
    packet_target.mkdir(parents=True)
    packet_source = ROOT / "results" / EXPERIMENT
    for name in (
        "build_metadata.json",
        "checksums.sha256",
        "config_manifest.json",
        "preflight.json",
        "public_manifest.json",
        "reference_manifest.json",
        "request_manifest.json",
    ):
        shutil.copy2(packet_source / name, packet_target / name)
    copy_tree(packet_source / "images", packet_target / "images")
    copy_tree(packet_source / "contact_sheets", packet_target / "contact_sheets")

    rows = []
    for path in sorted(STAGE.rglob("*")):
        if not path.is_file() or path.name in ("SOURCE_MANIFEST.json", "dataset-metadata.json"):
            continue
        rows.append({
            "path": path.relative_to(STAGE).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    manifest = {
        "experiment_id": EXPERIMENT,
        "source_files": rows,
        "file_count": len(rows),
        "notes": [
            "Private source dataset for a bounded 18-request diagnostic.",
            "It contains the privileged reference map; the model receives only the frozen RGB request image and prompt.",
            "Contact sheets are human-review-only and are never passed to the model.",
            "The kernel verifies every source hash before inference.",
        ],
    }
    (STAGE / "SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "title": "RuleShift VLM atomic visual grounding v1 source",
        "id": "tiennamlee/ruleshift-vlm-atomic-visual-v1-source",
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (STAGE / "dataset-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    if UPLOAD.exists():
        shutil.rmtree(UPLOAD)
    UPLOAD.mkdir(parents=True)
    archive = UPLOAD / "ruleshift-vlm-atomic-visual-v1-source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(STAGE.rglob("*")):
            if not path.is_file() or path.name == "dataset-metadata.json":
                continue
            zf.write(path, path.relative_to(STAGE).as_posix())
    (UPLOAD / "dataset-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "stage": str(STAGE),
        "upload": str(UPLOAD),
        "files": len(rows),
        "bytes": sum(row["size_bytes"] for row in rows),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
