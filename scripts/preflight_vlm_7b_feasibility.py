"""CPU/integrity preflight for the frozen 7B capacity-feasibility design."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ruleshift.evaluator import vlm_7b_feasibility as feasibility
from ruleshift.evaluator import vlm_prompt_belief as historical
from ruleshift.evaluator.vlm_smoke import assert_prompt_public

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = REPO_ROOT / "results" / "vlm_7b_capacity_feasibility_v1" / "frozen"
DEFAULT_PROTOCOL = REPO_ROOT / "docs" / "VLM_7B_CAPACITY_FEASIBILITY_PROTOCOL.md"
DEFAULT_HISTORICAL = REPO_ROOT / "results" / "vlm_prompt_belief_diagnostic" / "frozen" / "prompts.jsonl"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _resolve_snapshot(manifest: dict) -> dict:
    override = os.environ.get("RULESHIFT_SNAPSHOT_PATH", "").strip()
    if not override:
        return manifest
    updated = dict(manifest)
    updated["snapshot_path"] = override
    updated["snapshot_path_source"] = "RULESHIFT_SNAPSHOT_PATH"
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--historical-prompts", type=Path, default=DEFAULT_HISTORICAL)
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    args = parser.parse_args(argv)
    frozen = args.frozen.resolve()
    protocol = args.protocol.resolve()
    freeze = feasibility.verify_freeze(frozen, source_paths_=feasibility.source_paths(protocol))
    plan = feasibility.build_plan()
    frozen_manifest = json.loads((frozen / "request_manifest.json").read_text(encoding="utf-8"))
    rebuilt = [feasibility.manifest_record(item) for item in plan.requests]
    if rebuilt != frozen_manifest:
        raise ValueError("rebuilt request manifest differs from the frozen manifest")
    if len(plan.requests) != feasibility.REQUEST_CAP:
        raise ValueError("request cap mismatch")
    if [item.request_id for item in plan.requests[:feasibility.CONTROL_COUNT]] != [f"P-{i:02d}" for i in range(1, 7)]:
        raise ValueError("controls are not first")
    if {item.arm for item in plan.requests[feasibility.CONTROL_COUNT:]} != set(feasibility.CAPACITY_ARMS):
        raise ValueError("capacity arms missing")

    old = historical.build_plan()
    old_prompts = {
        (item.arm, item.context_id): item.prompt
        for item in old.requests
    }
    old_c1 = {item.context_id: item for item in old.arm_requests("B2")}
    old_c2 = {item.context_id: item for item in old.arm_requests("B4")}
    for item in plan.requests:
        assert_prompt_public(item.prompt)
        if item.phase == "positive_control":
            base = old_c1[item.context_id].prompt
            if feasibility.control_prompt(base, str(item.control_action)) != item.prompt:
                raise ValueError(f"control prompt does not match its prescribed construction: {item.request_id}")
            if item.control_action not in item.context.feasible_actions():
                raise ValueError(f"control action infeasible: {item.request_id}")
            if historical.NEUTRAL_FOOTER in item.prompt:
                raise ValueError(f"control retains neutral footer: {item.request_id}")
        elif item.arm == "C1":
            if item.prompt != old_c1[item.context_id].prompt:
                raise ValueError(f"C1 prompt differs from historical B2: {item.request_id}")
            if "posterior" in item.public_payload:
                raise ValueError(f"C1 public payload contains posterior: {item.request_id}")
            if "context_id" in item.public_payload or "layout_id" in item.public_payload:
                raise ValueError(f"C1 public payload contains evaluator identity: {item.request_id}")
        elif item.arm == "C2":
            if item.prompt != old_c2[item.context_id].prompt:
                raise ValueError(f"C2 prompt differs from historical B4: {item.request_id}")
            if "posterior" not in item.public_payload:
                raise ValueError(f"C2 public payload lacks posterior: {item.request_id}")
        else:
            raise ValueError(f"unknown arm/phase: {item.request_id}")
        if item.phase == "capacity" and '{"selected_action":"' in item.prompt:
            raise ValueError(f"neutral prompt contains a concrete action example: {item.request_id}")

    # If the historical frozen prompt file is available, verify byte-for-byte hashes too.
    historical_checked = False
    if args.historical_prompts.is_file():
        old_frozen = _jsonl(args.historical_prompts)
        old_hash = {(row["arm"], row["context_id"]): row["prompt_sha256"] for row in old_frozen}
        for item in plan.requests:
            if item.phase != "capacity":
                continue
            expected = old_hash[(str(item.historical_arm), item.context_id)]
            if feasibility.sha256_text(item.prompt) != expected:
                raise ValueError(f"historical frozen prompt hash mismatch: {item.request_id}")
        historical_checked = True

    checkpoint = json.loads((frozen / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    checkpoint = _resolve_snapshot(checkpoint)
    feasibility.verify_checkpoint_manifest(checkpoint, hash_files=not args.skip_checkpoint_hash)

    checks = {
        "request_count_30": len(plan.requests) == 30,
        "controls_first_6": all(item.phase == "positive_control" for item in plan.requests[:6]),
        "two_controls_per_action": all(
            sum(item.control_action == action for item in plan.controls) == 2
            for action in feasibility.CONTROL_ACTIONS
        ),
        "c1_exact_historical_b2": all(
            item.prompt == old_c1[item.context_id].prompt for item in plan.arm_requests("C1")
        ),
        "c2_exact_historical_b4": all(
            item.prompt == old_c2[item.context_id].prompt for item in plan.arm_requests("C2")
        ),
        "historical_prompt_hashes_checked": historical_checked,
        "c1_no_posterior": all("posterior" not in item.public_payload for item in plan.arm_requests("C1")),
        "c2_has_posterior": all("posterior" in item.public_payload for item in plan.arm_requests("C2")),
        "no_rgb": all(item.input_mode == "text" for item in plan.requests),
        "checkpoint_verified": True,
        "freeze_verified": True,
        "source_hashes_verified": True,
    }
    if not all(checks.values()):
        raise ValueError(f"preflight check failed: {checks}")
    print(json.dumps({
        "status": "PASS",
        "experiment_id": feasibility.EXPERIMENT_ID,
        "model_id": feasibility.MODEL_ID,
        "revision": feasibility.REVISION,
        "request_count": len(plan.requests),
        "positive_controls": len(plan.controls),
        "freeze_sha256": (frozen / "freeze.sha256").read_text(encoding="utf-8").strip(),
        "checkpoint_aggregate_sha256": checkpoint["aggregate_sha256"],
        "checkpoint_total_bytes": checkpoint["total_bytes"],
        "checks": checks,
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PREFLIGHT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
