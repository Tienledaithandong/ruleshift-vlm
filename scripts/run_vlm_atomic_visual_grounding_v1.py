"""CLI for the isolated 18-request atomic visual-grounding diagnostic."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import (
    EXPERIMENT_ID,
    MODEL_ID,
    MODEL_REVISION,
    load_bundle,
)
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1_runner import (
    FROZEN_ARTIFACT_DIGEST,
    RunnerError,
    SyntheticBackend,
    preflight_bundle,
    run_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


def _summary(summary: dict[str, Any]) -> str:
    keep = {
        key: summary.get(key)
        for key in (
            "status",
            "request_accounting",
            "valid_response_rate",
            "format_failures",
            "semantic_errors",
            "visual",
            "masked",
            "task_families",
            "both_correct_semantic_pairs",
            "both_correct_semantic_pair_rate",
            "paired_visual_correct",
            "paired_masked_correct",
            "paired_visual_minus_masked",
            "gates",
            "all_preregistered_gates_passed",
            "runtime_seconds",
        )
    }
    return json.dumps(keep, indent=2, sort_keys=True, default=str)


def _compact_load_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    compact = {key: value for key, value in metadata.items() if key != "quantization_audit"}
    audit = metadata.get("quantization_audit") or {}
    compact["quantization_audit"] = {
        key: audit.get(key)
        for key in (
            "quantization_backend",
            "quant_type",
            "double_quant",
            "compute_dtype",
            "quantized_module_count",
            "quantized_parameter_numel",
            "parameter_dtypes",
            "nonquantized_parameter_dtypes",
            "total_parameter_numel",
        )
    }
    return compact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "synthetic", "execute"), required=True)
    parser.add_argument("--root", type=Path, default=PACKET)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    bundle = load_bundle(root)
    audit = preflight_bundle(root)
    if args.mode == "preflight":
        print(json.dumps(audit, indent=2, sort_keys=True))
        return 0 if audit["status"] == "CPU_READY_FOR_KAGGLE" else 2
    if args.out is None:
        parser.error("--out is required for synthetic and execute modes")
    if args.mode == "synthetic":
        synthetic = SyntheticBackend(bundle)
        summary = run_experiment(synthetic, bundle, args.out, write=False)
        print(_summary(summary))
        return 0 if summary["status"] == "ATOMIC_DIAGNOSTIC_GATES_PASSED" else 1
    if args.snapshot is None:
        parser.error("--snapshot is required for execute mode")
    if audit["status"] != "CPU_READY_FOR_KAGGLE":
        raise RunnerError("packet preflight is not ready")
    if (args.out / "run_summary.json").exists():
        raise RunnerError(f"refusing to rerun an existing execution: {args.out}")
    snapshot = args.snapshot.resolve()
    if not snapshot.is_dir():
        raise SystemExit(f"snapshot directory not found: {snapshot}")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from ruleshift.agents.vlm_nf4_backend import (
        FrozenQwenNF4Backend,
        quantization_payload,
    )

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RunnerError(f"execute requires exactly one CUDA device, got {torch.cuda.device_count()}")
    backend = FrozenQwenNF4Backend("7b", snapshot)
    backend.load()
    if backend.model_id != MODEL_ID or backend.revision != MODEL_REVISION:
        raise RunnerError(f"model identity mismatch: {backend.model_id}@{backend.revision}")
    observed_quantization = quantization_payload()
    expected_quantization = dict(bundle.config_manifest["quantization"])
    for key, value in expected_quantization.items():
        if observed_quantization.get(key) != value:
            raise RunnerError(f"quantization mismatch for {key}: {observed_quantization.get(key)!r} != {value!r}")
    args.out.mkdir(parents=True, exist_ok=True)
    load_metadata = dict(backend.load_metadata)
    (args.out / "model_load_metadata.json").write_text(
        json.dumps(load_metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    execution_metadata = {
        "schema_version": "atomic-execution-metadata-v1",
        "experiment_id": EXPERIMENT_ID,
        "artifact_digest": FROZEN_ARTIFACT_DIGEST,
        "mode": "execute",
        "backend_id": backend.backend_id,
        "model_id": backend.model_id,
        "revision": backend.revision,
        "snapshot_path": str(snapshot),
        "quantization": observed_quantization,
        "model_load_metadata": _compact_load_metadata(load_metadata),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            "gpu_free_memory_bytes": int(torch.cuda.mem_get_info(0)[0]),
            "transformers": __import__("transformers").__version__,
            "accelerate": __import__("accelerate").__version__,
            "bitsandbytes": __import__("bitsandbytes").__version__,
        },
    }
    (args.out / "execution_metadata.json").write_text(
        json.dumps(execution_metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = run_experiment(backend, bundle, args.out)
    print(_summary(summary))
    return 0 if summary["request_accounting"]["attempted"] == 18 else 1


if __name__ == "__main__":
    raise SystemExit(main())
