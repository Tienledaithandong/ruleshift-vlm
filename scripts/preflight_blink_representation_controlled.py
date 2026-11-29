"""Validate the frozen CPU packet and print its checks.  No inference."""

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
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = preflight_packet(args.packet)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
