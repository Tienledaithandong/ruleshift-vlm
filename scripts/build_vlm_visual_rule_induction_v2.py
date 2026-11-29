"""Build and audit the RuleShift-VLM v2 visual benchmark on CPU.

This script never loads a model, never sends a request, and never imports
torch/transformers.  It writes generated artifacts under results/, which is
git-ignored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruleshift.evaluator.vlm_visual_audit import run_cpu_audit
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import artifact_digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="results/vlm_visual_rule_induction_v2",
        help="output directory (default: results/vlm_visual_rule_induction_v2)",
    )
    parser.add_argument("--no-write", action="store_true", help="audit in memory only")
    args = parser.parse_args(argv)
    bundle, _, audit = run_cpu_audit(args.out, write=not args.no_write)
    summary = {
        "experiment_id": audit["experiment_id"],
        "status": audit["status"],
        "artifact_digest": artifact_digest(bundle),
        "request_count": len(bundle.requests),
        "authorized_inference_requests": 0,
        "gates": {gate["name"]: gate["passed"] for gate in audit["gates"]},
        "decision": audit["decision"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if audit["status"] == "CPU_READY_FOR_HUMAN_GATE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
