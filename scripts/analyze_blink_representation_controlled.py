"""Score frozen responses for the P2 controlled pilot.  Does not call a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator.blink_representation_controlled import score_predictions, sha256_file, write_json


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, default=ROOT / "results" / "blink_representation_controlled_v1")
    parser.add_argument("--responses", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    args = parser.parse_args()
    packet = args.packet
    payload_path = packet / "synthetic" / "request_payloads.jsonl"
    response_path = args.responses or (packet / "synthetic" / "responses.jsonl")
    payloads = _read_jsonl(payload_path)
    responses = _read_jsonl(response_path)
    references = json.loads((packet / "reference_manifest.json").read_text(encoding="utf-8"))["samples"]
    if len(payloads) != 192 or len(responses) != 192:
        raise SystemExit("expected 192 payloads and 192 responses")
    if {row["request_id"] for row in payloads} != {row["request_id"] for row in responses}:
        raise SystemExit("response request IDs do not match the frozen request plan")
    if any(row.get("evidence_class") == "SYNTHETIC_PIPELINE_TEST_ONLY" for row in payloads):
        evidence_class = "SYNTHETIC_PIPELINE_TEST_ONLY"
    else:
        evidence_class = "MODEL_OUTPUT"
    scores = score_predictions(payloads, responses, references, bootstrap_iterations=args.bootstrap_iterations)
    scores["evidence_class"] = evidence_class
    scores["response_sha256"] = sha256_file(response_path)
    scores["payload_sha256"] = sha256_file(payload_path)
    if args.out is not None:
        write_json(args.out, scores)
    print(json.dumps({key: scores[key] for key in ("evidence_class", "conditions", "primary_R2_vs_R3")}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
