"""Execute the frozen BLINK re-baseline, or run CPU preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruleshift.agents.vlm_nf4_backend import FrozenQwenNF4Backend
from ruleshift.evaluator.blink_rebaseline import (
    EXPERIMENT_ID,
    MODEL_REVISION,
    load_bundle,
    preflight_bundle,
    run_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "execute"), required=True)
    parser.add_argument("--root", type=Path, default=PACKET)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args(argv)
    packet_root = args.root.resolve()
    if args.mode == "preflight":
        report = preflight_bundle(packet_root)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "failed_checks": [item["name"] for item in report["failed_checks"]]}, sort_keys=True))
        return 0 if report["status"] == "CPU_READY_FOR_KAGGLE" else 2
    if args.snapshot is None:
        parser.error("--snapshot is required for execute")
    snapshot = args.snapshot.resolve()
    if snapshot.name != MODEL_REVISION:
        raise SystemExit(f"snapshot directory must end in the pinned revision {MODEL_REVISION}: {snapshot}")
    bundle = load_bundle(packet_root)
    backend = FrozenQwenNF4Backend("7b", snapshot)
    output_root = (args.out or packet_root).resolve()
    summary = run_experiment(backend, bundle, output_root)
    print(json.dumps({
        "status": summary["status"],
        "attempted": summary["request_accounting"]["attempted"],
        "remaining": summary["request_accounting"]["remaining"],
        "visual_accuracy": summary["results"]["condition_results"]["visual"]["accuracy"],
        "text_accuracy": summary["results"]["condition_results"]["text_only"]["accuracy"],
    }, sort_keys=True))
    return 0 if summary["status"].startswith("BLINK_REBASELINE_COMPLETED") else 1


if __name__ == "__main__":
    raise SystemExit(main())

