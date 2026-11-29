"""Create the immutable NF4 experiment freeze from exact local checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ruleshift.evaluator import vlm_nf4_capacity as nf4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = ROOT / "results" / "vlm_nf4_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = ROOT / "docs" / "VLM_NF4_CAPACITY_PROTOCOL.md"


def _snapshot(model_key: str) -> Path:
    env_name = f"RULESHIFT_{model_key.upper()}_SNAPSHOT_PATH"
    raw = os.environ.get(env_name, "").strip()
    if raw:
        return Path(raw).resolve()
    revision = nf4.MODEL_SPECS[model_key]["revision"]
    directory = "qwen_snapshot" if model_key == "3b" else "qwen_7b_snapshot"
    return (ROOT / "kaggle_stage" / directory / revision).resolve()


def _preservation_ledger() -> dict[str, Any]:
    paths = [
        ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "frozen" / "freeze.json",
        ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "frozen" / "freeze.sha256",
        ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "hardware_stop.json",
        ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "request_accounting.json",
        ROOT / "results" / "vlm_prompt_belief_diagnostic" / "frozen" / "freeze.json",
        ROOT / "results" / "vlm_prompt_belief_diagnostic" / "frozen" / "checkpoint_manifest.json",
        ROOT / "results" / "kaggle_belief_output_v3" / "results" / "vlm_prompt_belief_diagnostic" / "real" / "parsed.jsonl",
    ]
    rows = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"preservation target missing: {path}")
        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": nf4.file_sha256(path),
            "must_remain_unchanged": True,
        })
    return {
        "version": "vlm-nf4-preservation-ledger-v1",
        "purpose": "The closed 3B BF16 evidence and the hardware-blocked 7B BF16 freeze are read-only inputs to this experiment.",
        "historical_requests_resumed": False,
        "historical_bf16_responses_reused": False,
        "records": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    protocol = args.protocol.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing freeze: {out}")
    out.mkdir(parents=True, exist_ok=True)
    snapshots = {key: _snapshot(key) for key in nf4.MODEL_KEYS}
    plan = nf4.build_plan()
    manifests = {
        key: nf4.build_checkpoint_manifest(key, snapshots[key], hash_files=not args.skip_checkpoint_hash)
        for key in nf4.MODEL_KEYS
    }
    ledger = _preservation_ledger()
    nf4.write_json(out / "preservation_ledger.json", ledger)
    freeze = nf4.freeze_artifacts(out, plan, manifests, protocol=protocol)
    nf4.write_json(out / "model_runtime.json", {
        "models": {key: {"model_id": nf4.MODEL_SPECS[key]["model_id"], "revision": nf4.MODEL_SPECS[key]["revision"], "snapshot_env": f"RULESHIFT_{key.upper()}_SNAPSHOT_PATH", "aggregate_sha256": manifests[key]["aggregate_sha256"]} for key in nf4.MODEL_KEYS},
        "quantization": nf4.quantization_payload(),
        "dependencies": nf4.dependency_payload(),
        "generation": nf4.runtime_contract()["generation"],
        "memory_gates": nf4.MEMORY_GATES,
    })
    print(json.dumps({"status": "FROZEN", "freeze_sha256": (out / "freeze.sha256").read_text(encoding="utf-8").strip(), "requests": len(plan.requests), "checkpoint_aggregates": {key: manifests[key]["aggregate_sha256"] for key in nf4.MODEL_KEYS}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

