"""Build the frozen BLINK 60-sample/120-request packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruleshift.evaluator.blink_rebaseline import EXPERIMENT_ID, build_packet

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "external" / "blink" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / EXPERIMENT_ID)
    args = parser.parse_args(argv)
    metadata = build_packet(args.raw.resolve(), args.out.resolve())
    print(json.dumps(metadata, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

