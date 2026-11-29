"""Stage the minimal private source tree for the v2 Kaggle run."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "kaggle_stage" / "vlm_visual_v2_source"
UPLOAD = ROOT / "kaggle_stage" / "vlm_visual_v2_upload"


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
    shutil.copy2(
        ROOT / "scripts" / "run_vlm_visual_rule_induction_v2.py",
        STAGE / "scripts" / "run_vlm_visual_rule_induction_v2.py",
    )
    docs = [
        "VISUAL_RULE_INDUCTION_V2_DESIGN.md",
        "VISUAL_RULE_INDUCTION_V2_PROTOCOL.md",
        "VISUAL_RULE_INDUCTION_V2_CPU_AUDIT.md",
    ]
    (STAGE / "docs").mkdir(parents=True)
    for name in docs:
        shutil.copy2(ROOT / "docs" / name, STAGE / "docs" / name)
    packet = STAGE / "results" / "vlm_visual_rule_induction_v2"
    packet.mkdir(parents=True)
    for name in (
        "README.md",
        "public_manifest.json",
        "request_manifest.json",
        "cache_manifest.json",
        "baselines.json",
        "cpu_audit.json",
        "checksums.sha256",
    ):
        shutil.copy2(ROOT / "results" / "vlm_visual_rule_induction_v2" / name, packet / name)
    copy_tree(
        ROOT / "results" / "vlm_visual_rule_induction_v2" / "images",
        packet / "images",
    )
    manifest_rows = []
    for path in sorted(STAGE.rglob("*")):
        if not path.is_file() or path.name in ("SOURCE_MANIFEST.json", "dataset-metadata.json"):
            continue
        manifest_rows.append({
            "path": str(path.relative_to(STAGE)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    manifest = {
        "experiment_id": "vlm_visual_rule_induction_v2",
        "source_files": manifest_rows,
        "file_count": len(manifest_rows),
        "notes": [
            "This source dataset excludes contact sheets and the privileged reference document.",
            "The kernel copies the source to writable storage and verifies every hash before inference.",
        ],
    }
    (STAGE / "SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "title": "RuleShift VLM visual rule induction v2 source",
        "id": "tiennamlee/ruleshift-vlm-visual-v2-source",
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (STAGE / "dataset-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if UPLOAD.exists():
        shutil.rmtree(UPLOAD)
    UPLOAD.mkdir(parents=True)
    archive = UPLOAD / "ruleshift-vlm-visual-v2-source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(STAGE.rglob("*")):
            if not path.is_file() or path.name == "dataset-metadata.json":
                continue
            zf.write(path, path.relative_to(STAGE).as_posix())
    (UPLOAD / "dataset-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"stage": str(STAGE), "upload": str(UPLOAD), "files": len(manifest_rows), "bytes": sum(row["size_bytes"] for row in manifest_rows), "archive_bytes": archive.stat().st_size}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
