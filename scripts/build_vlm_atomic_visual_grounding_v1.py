"""Build the frozen atomic visual-grounding packet."""

from __future__ import annotations

import json
from pathlib import Path

from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import (
    EXPERIMENT_ID,
    build_bundle,
    canonical_json,
)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


def main() -> int:
    PACKET.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle(PACKET)
    metadata = {
        "experiment_id": EXPERIMENT_ID,
        "artifact_digest": bundle.digest(),
        "request_count": len(bundle.requests),
        "visual_count": sum(request.kind == "visual" for request in bundle.requests),
        "masked_count": sum(request.kind == "masked_control" for request in bundle.requests),
        "pair_count": len({request.pair_id for request in bundle.requests}),
        "image_count": len(bundle.image_bytes),
        "contact_sheet_count": len(bundle.contact_sheet_bytes),
        "request_order": [request.request_id for request in bundle.requests],
    }
    (PACKET / "build_metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(canonical_json(metadata))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
