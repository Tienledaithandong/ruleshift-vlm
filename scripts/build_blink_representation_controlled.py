"""Build the frozen 48-sample CPU packet.  No model or tool is loaded."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator.blink_representation_packet import build_packet


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, default=ROOT / "results" / "blink_representation_controlled_v1")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "external" / "blink" / "raw")
    parser.add_argument("--prior-manifest", type=Path, default=ROOT / "results" / "blink_qwen7b_nf4_rebaseline_v1" / "request_manifest.json")
    parser.add_argument("--no-synthetic", action="store_true")
    args = parser.parse_args()
    summary = build_packet(args.packet, args.raw, args.prior_manifest, build_synthetic=not args.no_synthetic)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
