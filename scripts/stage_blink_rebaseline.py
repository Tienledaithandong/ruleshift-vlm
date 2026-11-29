"""Stage the private BLINK source packet and its Kaggle archive."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "blink_qwen7b_nf4_rebaseline_v1"
STAGE = ROOT / "kaggle_stage" / "blink_qwen7b_nf4_rebaseline_v1_source"
UPLOAD = ROOT / "kaggle_stage" / "blink_qwen7b_nf4_rebaseline_v1_upload"
DATASET_ID = "tiennamlee/ruleshift-blink-rebaseline-v1-source"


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
        "build_blink_rebaseline.py",
        "preflight_blink_rebaseline.py",
        "run_blink_rebaseline.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, STAGE / "scripts" / name)
    shutil.copy2(
        ROOT / "kaggle_stage" / "blink_qwen7b_nf4_rebaseline_v1_kernel" / "run_blink_rebaseline_kaggle.py",
        STAGE / "scripts" / "run_blink_rebaseline_kaggle.py",
    )
    (STAGE / "docs").mkdir(parents=True)
    shutil.copy2(ROOT / "docs" / "BLINK_REBASELINE_PROTOCOL.md", STAGE / "docs" / "BLINK_REBASELINE_PROTOCOL.md")
    packet_target = STAGE / "results" / EXPERIMENT
    packet_target.mkdir(parents=True)
    packet_source = ROOT / "results" / EXPERIMENT
    for name in (
        "build_metadata.json",
        "checksums.sha256",
        "config_manifest.json",
        "preflight.json",
        "preflight_console.log",
        "public_manifest.json",
        "reference_manifest.json",
        "request_manifest.json",
        "selection_audit.json",
    ):
        source = packet_source / name
        if not source.is_file():
            raise FileNotFoundError(f"required packet file missing: {source}")
        shutil.copy2(source, packet_target / name)
    copy_tree(packet_source / "images", packet_target / "images")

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
            "Private source dataset for the frozen 60-sample/120-request BLINK re-baseline.",
            "It contains the privileged reference manifest and original official images; the model receives only request prompts and image arrays from the packet.",
            "The kernel verifies every source hash and the frozen artifact digest before inference.",
        ],
    }
    (STAGE / "SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "title": "RuleShift BLINK re-baseline v1 source",
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
    }
    (STAGE / "dataset-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    if UPLOAD.exists():
        shutil.rmtree(UPLOAD)
    UPLOAD.mkdir(parents=True)
    archive = UPLOAD / f"{DATASET_ID.split('/')[1]}.zip"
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
        "dataset_id": DATASET_ID,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

