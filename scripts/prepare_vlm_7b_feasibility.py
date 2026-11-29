"""Freeze the 7B capacity-feasibility design before any model request."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ruleshift.evaluator import vlm_7b_feasibility as feasibility

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = REPO_ROOT / "docs" / "VLM_7B_CAPACITY_FEASIBILITY_PROTOCOL.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    snapshot = args.snapshot.resolve()
    out = args.out.resolve()
    protocol = args.protocol.resolve()
    if (out / "freeze.json").exists():
        raise FileExistsError(f"refusing to overwrite an existing freeze: {out}")
    if not protocol.is_file():
        raise FileNotFoundError(f"protocol not found: {protocol}")
    checkpoint = feasibility.build_checkpoint_manifest(snapshot)
    plan = feasibility.build_plan()
    freeze = feasibility.freeze_artifacts(
        plan,
        out,
        checkpoint_manifest=checkpoint,
        protocol_path=protocol,
        source_paths_=feasibility.source_paths(protocol),
    )
    print(json.dumps({
        "experiment_id": feasibility.EXPERIMENT_ID,
        "model_id": feasibility.MODEL_ID,
        "revision": feasibility.REVISION,
        "checkpoint_aggregate_sha256": checkpoint["aggregate_sha256"],
        "checkpoint_total_bytes": checkpoint["total_bytes"],
        "request_count": len(plan.requests),
        "controls": len(plan.controls),
        "freeze_sha256": freeze["freeze_sha256"] if "freeze_sha256" in freeze else (out / "freeze.sha256").read_text(encoding="utf-8").strip(),
        "out": str(out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
