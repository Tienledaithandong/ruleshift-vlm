"""CLI for the frozen 36-request v2 visual smoke; no model is imported in preflight."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    CANDIDATE_IDS,
    canonical_json,
    build_bundle,
)
from ruleshift.evaluator.vlm_visual_rule_induction_v2_runner import (
    RunnerError,
    execute,
    ordered_requests,
    preflight,
)


def _summary(summary: dict[str, Any]) -> str:
    keep = {
        key: summary.get(key)
        for key in (
            "status",
            "mode",
            "requests_attempted",
            "requests_remaining",
            "positive_controls",
            "nuisance_controls",
            "base",
            "gates",
            "all_preregistered_gates_passed",
            "technical_failure",
            "wall_seconds",
        )
    }
    return json.dumps(keep, indent=2, sort_keys=True, default=str)


class SyntheticOracleBackend:
    """Pipeline-only stub. It is never evidence and is marked as synthetic."""

    backend_id = "SYNTHETIC_ORACLE_STUB_NOT_A_MODEL"

    def __init__(self, bundle) -> None:
        contexts = {context.context_id: context for context in bundle.all_contexts}
        self._responses = {}
        for request in bundle.requests:
            context = contexts[request.context_id]
            self._responses[(request.prompt, request.image_sha256)] = canonical_json(
                context.oracle_prediction().as_payload()
            )
        self.last_metadata: dict[str, Any] = {}

    def generate(self, request):
        from ruleshift.agents.vlm_backend import ModelResponse

        key = (request.prompt, request.image_hash)
        if key not in self._responses:
            raise RunnerError("synthetic stub received an unknown request")
        text = self._responses[key]
        self.last_metadata = {
            "image_seen": True,
            "vision_tensor_shape": [1, 3, 2, 2],
            "image_grid_thw": None,
            "gpu_time_s": 0.0,
            "cuda_peak_allocated_bytes": 0,
            "cuda_peak_reserved_bytes": 0,
            "synthetic_stub": True,
            "model_loaded": False,
        }
        return ModelResponse(
            text=text,
            input_tokens=len(request.prompt.split()),
            output_tokens=len(text.split()),
            latency_ms=0.0,
            model_id=request.model_id,
            backend_id=self.backend_id,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "synthetic", "execute"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args(argv)
    bundle = build_bundle()
    audit = preflight(bundle)
    if args.mode == "preflight":
        print(json.dumps({"preflight": audit, "requests": len(ordered_requests(bundle))}, indent=2, sort_keys=True))
        return 0 if audit["passed"] else 2
    if args.out is None:
        parser.error("--out is required for synthetic and execute modes")
    if args.mode == "synthetic":
        backend = SyntheticOracleBackend(bundle)
        summary = execute(
            bundle,
            backend,
            args.out,
            mode="synthetic",
            backend_metadata={"synthetic_stub": True, "model_loaded": False},
        )
        print(_summary(summary))
        return 0 if summary["status"] == "COMPLETE" else 1
    if args.snapshot is None:
        parser.error("--snapshot is required for execute mode")
    snapshot = args.snapshot.resolve()
    if not snapshot.is_dir():
        raise SystemExit(f"snapshot directory not found: {snapshot}")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from ruleshift.agents.vlm_nf4_backend import (
        FrozenQwenNF4Backend,
        quantization_payload,
    )

    backend = FrozenQwenNF4Backend("7b", snapshot)
    backend.load()
    metadata = {
        "backend_id": backend.backend_id,
        "model_id": backend.model_id,
        "revision": backend.revision,
        "quantization": quantization_payload(),
        "load_metadata": dict(backend.load_metadata),
        "quantization_audit": dict(backend.quantization_audit),
        "snapshot_path": str(snapshot),
    }
    summary = execute(bundle, backend, args.out, mode="execute", backend_metadata=metadata)
    print(_summary(summary))
    return 0 if summary["status"] in ("COMPLETE", "POSITIVE_CONTROL_GATE_FAILED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
