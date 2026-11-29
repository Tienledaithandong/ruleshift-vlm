"""Dry-run gate for the P2 controlled pilot.  Real inference is not implemented here."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator.blink_representation_controlled import preflight_packet


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, default=ROOT / "results" / "blink_representation_controlled_v1")
    parser.add_argument("--execute", action="store_true", help="blocked in this stage")
    args = parser.parse_args()
    report = preflight_packet(args.packet)
    if not report["ok"]:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1
    if args.execute:
        print("BLOCKED: real R2/R3 payloads and a separate human GO are required; zero requests executed")
        return 2
    print(json.dumps({"status": "DRY_RUN_OK", "executed_requests": 0, "preflight_ok": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
