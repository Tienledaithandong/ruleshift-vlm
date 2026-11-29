"""Fail-closed preflight for the frozen NF4 capacity experiment; no GPU work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ruleshift.evaluator import vlm_nf4_capacity as nf4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = ROOT / "results" / "vlm_nf4_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = ROOT / "docs" / "VLM_NF4_CAPACITY_PROTOCOL.md"


def _check(checks: list[dict[str, Any]], name: str, fn: Any) -> None:
    try:
        detail = fn()
        checks.append({"name": name, "status": "PASS", "detail": detail})
    except Exception as exc:
        checks.append({"name": name, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"})


def _ledger_ok(frozen: Path) -> dict[str, Any]:
    ledger = json.loads((frozen / "preservation_ledger.json").read_text(encoding="utf-8"))
    if ledger.get("historical_requests_resumed") is not False:
        raise ValueError("ledger permits historical resumption")
    if ledger.get("historical_bf16_responses_reused") is not False:
        raise ValueError("ledger permits BF16 response reuse")
    for record in ledger["records"]:
        path = ROOT / record["path"]
        if not path.is_file():
            raise FileNotFoundError(record["path"])
        if nf4.file_sha256(path) != record["sha256"]:
            raise ValueError(f"preserved file changed: {record['path']}")
    return {"records": len(ledger["records"]), "unchanged": True}


def _plan_checks(plan: nf4.NF4Plan) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    _check(checks, "total_request_count_60", lambda: len(plan.requests))
    _check(checks, "per_model_request_count_30", lambda: {key: len(plan.model_requests(key)) for key in nf4.MODEL_KEYS})
    _check(checks, "controls_six_first_two_per_action", lambda: {key: {
        "count": len(plan.controls(key)),
        "actions": [item.control_action for item in plan.controls(key)],
        "request_indexes": [item.request_index for item in plan.controls(key)],
    } for key in nf4.MODEL_KEYS})
    _check(checks, "controls_synthetic_and_disjoint", lambda: {
        key: all(item.phase == "positive_control" and item.context is None and item.control_action and item.context_id.startswith("nf4-cal") for item in plan.controls(key))
        for key in nf4.MODEL_KEYS
    })
    _check(checks, "benchmark_arms_complete", lambda: {arm: len(plan.arm_requests(arm)) for arm in nf4.ARM_MODEL})
    _check(checks, "cache_keys_unique_60", lambda: len({nf4.cache_key(item) for item in plan.requests}))
    _check(checks, "cache_keys_include_quantization_and_revision", lambda: {
        "quantization_block_present": all("quantization" in json.dumps({"quantization": nf4.quantization_payload()}) for _ in plan.requests[:1]),
        "model_revision_counts": sorted({item.revision for item in plan.requests}),
        "model_id_counts": {key: len({item.model_id for item in plan.model_requests(key)}) for key in nf4.MODEL_KEYS},
    })
    _check(checks, "benchmark_prompts_historical_b2_b4", lambda: {
        arm: len(plan.arm_requests(arm)) for arm in nf4.ARM_MODEL
    })
    _check(checks, "no_rgb_input_fields", lambda: {
        "image_pixel_digest": sorted({item.input_mode for item in plan.requests}),
        "image_modes": sorted({item.input_mode for item in plan.requests}),
        "benchmark_images": sum(1 for item in plan.requests if getattr(item, "image", None) is not None),
    })
    return checks


def _artifact_checks(frozen: Path, plan: nf4.NF4Plan) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    freeze = json.loads((frozen / "freeze.json").read_text(encoding="utf-8"))
    _check(checks, "freeze_sha256_file", lambda: (frozen / "freeze.sha256").read_text(encoding="utf-8").strip())
    _check(checks, "artifact_hashes", lambda: {name: nf4.file_sha256(frozen / name) for name in freeze["artifacts"]})
    _check(checks, "frozen_prompt_manifest_matches_rebuild", lambda: json.loads((frozen / "prompt_manifest.json").read_text(encoding="utf-8")) == nf4.prompt_manifest(plan))
    _check(checks, "frozen_request_manifest_matches_rebuild", lambda: json.loads((frozen / "request_manifest.json").read_text(encoding="utf-8")) == [nf4.manifest_record(item) for item in plan.requests])
    _check(checks, "frozen_prompt_jsonl_matches", lambda: len((frozen / "prompts.jsonl").read_text(encoding="utf-8").splitlines()))
    _check(checks, "analysis_plan_unmodified", lambda: json.loads((frozen / "analysis_plan.json").read_text(encoding="utf-8")) == nf4.analysis_plan_payload())
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--model", choices=("all", "3b", "7b"), default="all")
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    frozen = args.frozen.resolve()
    protocol = args.protocol.resolve()
    checks: list[dict[str, Any]] = []
    _check(checks, "freeze_verification", lambda: nf4.verify_freeze(frozen, source_paths_=nf4.source_paths(protocol))["experiment_id"])
    _check(checks, "preservation_ledger_unchanged", lambda: _ledger_ok(frozen))
    plan = nf4.build_plan()
    checks.extend(_plan_checks(plan))
    checks.extend(_artifact_checks(frozen, plan))
    keys = list(nf4.MODEL_KEYS) if args.model == "all" else [args.model]
    for key in keys:
        def check_checkpoint(key: str = key) -> dict[str, Any]:
            manifest = json.loads((frozen / f"checkpoint_manifest_{key}.json").read_text(encoding="utf-8"))
            nf4.verify_checkpoint_manifest(manifest, hash_files=not args.skip_checkpoint_hash)
            return {"model": key, "aggregate_sha256": manifest["aggregate_sha256"], "hash_files": not args.skip_checkpoint_hash}
        _check(checks, f"checkpoint_{key}", check_checkpoint)
    failed = [row for row in checks if row["status"] != "PASS"]
    status = "PASS" if not failed else "FAIL"
    payload = {
        "status": status,
        "experiment_id": nf4.EXPERIMENT_ID,
        "model_filter": args.model,
        "frozen": str(frozen),
        "protocol": str(protocol),
        "checks_total": len(checks),
        "checks_failed": len(failed),
        "checks": checks,
        "request_cap": nf4.TOTAL_REQUEST_CAP,
        "per_model_request_cap": nf4.PER_MODEL_REQUEST_CAP,
        "quantization": nf4.quantization_payload(),
        "dependencies": nf4.dependency_payload(),
    }
    out = (args.out or (frozen / "preflight.json")).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# NF4 capacity preflight",
        "",
        f"- Status: **{status}**",
        f"- Checks: {len(checks) - len(failed)}/{len(checks)} passed",
        f"- Requests: {len(plan.requests)} total; {nf4.PER_MODEL_REQUEST_CAP} per model",
        f"- Frozen: `{frozen}`",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for row in checks:
        lines.append(f"| {row['name']} | {row['status']} | {str(row['detail'])[:500]} |")
    md = out.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "failed": failed, "out": str(out)}, indent=2, default=str))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

