"""CPU-only preflight and synthetic dry run for the atomic visual packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import EXPERIMENT_ID
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1_runner import preflight_bundle

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PACKET)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = preflight_bundle(args.root.resolve())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "check_count": report["check_count"],
        "failed_checks": [item["name"] for item in report["failed_checks"]],
        "artifact_digest": report["artifact_digest"],
        "synthetic_dry_run": report["synthetic_dry_run"],
    }, sort_keys=True, indent=2))
    return 0 if report["status"] == "CPU_READY_FOR_KAGGLE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
