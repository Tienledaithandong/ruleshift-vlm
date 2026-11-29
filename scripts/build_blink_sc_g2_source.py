"""Assemble the private Kaggle source subset for the authorized SC G2 run.

The subset excludes evaluator-only labels, evaluator references, and the
privileged annotation file.  It contains the frozen public packet, the frozen
backend source, the two G2 scripts, and the model hash manifest.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "blink_representation_controlled_sc_only_v1"
PACKET = ROOT / "results" / EXPERIMENT / "g1_dift_final"
TARGET = ROOT / "kaggle_stage" / "blink_sc_g2_source"
MODEL_HASHES = ROOT / "kaggle_stage" / "model_hashes.json"


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    resolved = TARGET.resolve()
    expected_parent = (ROOT / "kaggle_stage").resolve()
    if resolved.parent != expected_parent or resolved.name != "blink_sc_g2_source":
        raise RuntimeError(f"refusing to clean unexpected target: {resolved}")
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)

    # Every public packet file, including maps, except evaluator-only data.
    for path in PACKET.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(PACKET)
        if relative.as_posix() == "evaluator_only/tool_only_results.json":
            continue
        target = TARGET / "results" / EXPERIMENT / "g1_dift_final" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    # Frozen backend/package source used by the runner.
    shutil.copytree(
        ROOT / "src" / "ruleshift", TARGET / "src" / "ruleshift",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "evaluator"),
    )
    (TARGET / "scripts").mkdir()
    for name in ("run_blink_sc_g2.py", "preflight_blink_sc_g2.py"):
        shutil.copyfile(ROOT / "scripts" / name, TARGET / "scripts" / name)
    shutil.copyfile(MODEL_HASHES, TARGET / "MODEL_MANIFEST.json")

    write_json(TARGET / "G2_AUTHORIZATION.json", {
        "authorization": "HUMAN DECISION - APPROVE G2: 96-REQUEST SC REPRESENTATION EXPERIMENT",
        "experiment_id": EXPERIMENT,
        "max_vlm_requests": 96,
        "max_allocated_gpu_device_hours": 2.0,
        "automatic_retries": 0,
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "model_revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "backend_id": "TRANSFORMERS_FROZEN_QWEN25_VL_NF4",
        "free_kaggle_gpu_only": True,
        "training_fine_tuning_paid_gpu_prompt_tuning_annotation_development_dift_rerun_llmdet_vsbench_ruleshift_merge_extra_experiments": "not authorized",
    })
    (TARGET / "README.md").write_text(
        "# RuleShift BLINK SC G2 source\n\n"
        "Private, frozen source subset for the authorized 96-request SC G2 VLM run.\n\n"
        "It contains the corrected public DIFT packet (24 samples, 96 payloads, 48 original\n"
        "images, 24 R2 overlays, 24 R3 programs, 24 canonical records, 24 similarity maps),\n"
        "the frozen ruleshift backend source, the G2 runner/preflight, and the model hash\n"
        "manifest. evaluator_only/, evaluator references, and the privileged annotation\n"
        "file are intentionally absent. Every file is listed in SOURCE_MANIFEST.json.\n",
        encoding="utf-8",
    )
    write_json(TARGET / "dataset-metadata.json", {
        "id": "tiennamlee/ruleshift-blink-sc-g2-source-v1",
        "title": "RuleShift BLINK SC G2 source v1",
        "isPrivate": True,
        "licenses": [{"name": "CC0-1.0"}],
    })

    rows = []
    for path in sorted(TARGET.rglob("*")):
        if not path.is_file() or path.name in ("SOURCE_MANIFEST.json", "dataset-metadata.json"):
            continue
        rows.append({
            "path": path.relative_to(TARGET).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    write_json(TARGET / "SOURCE_MANIFEST.json", {
        "experiment_id": EXPERIMENT,
        "file_count": len(rows),
        "notes": [
            "Private source subset for the authorized 96-request SC G2 VLM run.",
            "Evaluator-only labels and evaluator references are excluded.",
            "The model receives only manifest prompts, image arrays, and the frozen R2/R3 tool projections.",
        ],
        "source_files": rows,
    })
    print(json.dumps({"target": str(TARGET), "file_count": len(rows), "bytes": sum(row["size_bytes"] for row in rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
