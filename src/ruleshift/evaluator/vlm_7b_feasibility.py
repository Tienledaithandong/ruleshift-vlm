"""Preregistered 7B capacity-feasibility design; CPU only. 30 model calls max."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleshift.agents.vlm_backend import ModelRequest
from ruleshift.evaluator import vlm_prompt_belief as historical
from ruleshift.evaluator import vlm_smoke
from ruleshift.evaluator.vlm_decision import (
    ACTIONS,
    DecisionContext,
    DecisionLibrary,
    DecisionPrediction,
    ReferenceLabel,
    baseline_predictions,
    build_development_library,
    score_decisions,
)

EXPERIMENT_ID = "vlm_7b_capacity_feasibility_v1"
SMOKE_VERSION = "vlm-7b-capacity-feasibility-v1"
PROMPT_VERSION = "vlm-prompt-belief-v1"
CONTROL_PROMPT_VERSION = "vlm-7b-positive-control-v1"
PARSER_VERSION = "vlm-smoke-direct-parser-v1"
SCORER_VERSION = "vlm-7b-capacity-scorer-v1"
REFERENCE_VERSION = "vlm-decision-reference-v1"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MAX_NEW_TOKENS = 32
DECODING_SEED = 20261126
REQUEST_CAP = 30
CONTROL_COUNT = 6
CAPACITY_ARMS = ("C1", "C2")
ARMS = CAPACITY_ARMS
ALL_PHASES = ("positive_control", "capacity")
CONTROL_ACTIONS = ("COMMIT", "PROBE_SIGN", "PROBE_BLUE")
CONTROL_PROMPT_FOOTER = (
    'Return ONLY one compact JSON object with exactly one key, "selected_action". '
    'Its value MUST be exactly "{action}". '
    "Do not include reasoning, markdown, code fences, or any other key."
)
CHECKPOINT_FILES = (
    ".gitattributes",
    "README.md",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


@dataclass(frozen=True)
class CapacityRequest:
    request_index: int
    request_id: str
    phase: str
    arm: str
    context_id: str
    context: DecisionContext
    label: ReferenceLabel
    prompt: str
    public_payload: Mapping[str, Any]
    control_action: str | None
    historical_arm: str | None

    @property
    def input_mode(self) -> str:
        return "text"


@dataclass(frozen=True)
class CapacityPlan:
    contexts: tuple[DecisionContext, ...]
    labels: tuple[ReferenceLabel, ...]
    requests: tuple[CapacityRequest, ...]

    @property
    def base_requests(self) -> tuple[CapacityRequest, ...]:
        return tuple(item for item in self.requests if item.phase == "capacity")

    @property
    def controls(self) -> tuple[CapacityRequest, ...]:
        return tuple(item for item in self.requests if item.phase == "positive_control")

    def arm_requests(self, arm: str) -> tuple[CapacityRequest, ...]:
        return tuple(item for item in self.requests if item.arm == arm)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def source_paths(protocol: Path) -> list[Path]:
    root = repo_root()
    return [
        root / "src" / "ruleshift" / "evaluator" / "vlm_decision.py",
        root / "src" / "ruleshift" / "evaluator" / "vlm_smoke.py",
        root / "src" / "ruleshift" / "evaluator" / "vlm_prompt_belief.py",
        root / "src" / "ruleshift" / "evaluator" / "vlm_smoke_parser.py",
        root / "src" / "ruleshift" / "evaluator" / "vlm_7b_feasibility.py",
        root / "src" / "ruleshift" / "agents" / "vlm_backend.py",
        root / "src" / "ruleshift" / "agents" / "vlm_7b_backend.py",
        root / "scripts" / "prepare_vlm_7b_feasibility.py",
        root / "scripts" / "preflight_vlm_7b_feasibility.py",
        root / "scripts" / "run_vlm_7b_feasibility.py",
        Path(protocol).resolve(),
    ]


def sha256_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, default=str) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")


def _control_contexts() -> dict[str, list[str]]:
    result: dict[str, list[str]] = {action: [] for action in CONTROL_ACTIONS}
    library = build_development_library()
    by_id = {context.context_id: label for context, label in zip(library.contexts, library.labels)}
    for context_id in vlm_smoke.BASE_IDS:
        action = by_id[context_id].best_action
        result[action].append(context_id)
    if any(len(ids) < 2 for ids in result.values()):
        raise ValueError(f"expected at least two contexts per action class, got {result}")
    return {action: ids[:2] for action, ids in result.items()}


def control_prompt(base_prompt: str, action: str) -> str:
    if action not in CONTROL_ACTIONS:
        raise ValueError(f"unknown control action: {action}")
    footer = CONTROL_PROMPT_FOOTER.format(action=action)
    if not base_prompt.endswith(historical.NEUTRAL_FOOTER):
        raise ValueError("base prompt does not end with the neutral footer")
    prompt = base_prompt[: -len(historical.NEUTRAL_FOOTER)] + footer
    vlm_smoke.assert_prompt_public(prompt)
    if historical.NEUTRAL_FOOTER in prompt:
        raise ValueError("control prompt retained the neutral footer")
    return prompt


def build_plan() -> CapacityPlan:
    library = build_development_library()
    by_id = {context.context_id: (context, label) for context, label in zip(library.contexts, library.labels)}
    old = historical.build_plan(library)
    c1 = {item.context_id: item for item in old.arm_requests("B2")}
    c2 = {item.context_id: item for item in old.arm_requests("B4")}
    controls = _control_contexts()
    requests: list[CapacityRequest] = []
    index = 0
    control_specs: list[tuple[str, str]] = []
    for action in CONTROL_ACTIONS:
        for context_id in controls[action]:
            control_specs.append((action, context_id))
    for action, context_id in control_specs:
        if context_id not in by_id or context_id not in c1:
            raise ValueError(f"missing control context: {context_id}")
        context, label = by_id[context_id]
        if action not in context.feasible_actions():
            raise ValueError(f"control action {action} is not feasible for {context_id}")
        index += 1
        base = c1[context_id]
        requests.append(CapacityRequest(
            request_index=index,
            request_id=f"P-{index:02d}",
            phase="positive_control",
            arm="PC",
            context_id=context_id,
            context=context,
            label=label,
            prompt=control_prompt(base.prompt, action),
            public_payload=dict(base.public_payload),
            control_action=action,
            historical_arm="B2",
        ))
    for block, context_id in enumerate(vlm_smoke.BASE_IDS):
        context, label = by_id[context_id]
        order = ("C1", "C2") if block % 2 == 0 else ("C2", "C1")
        for arm in order:
            source = c1[context_id] if arm == "C1" else c2[context_id]
            index += 1
            requests.append(CapacityRequest(
                request_index=index,
                request_id=f"{arm}-{block + 1:02d}",
                phase="capacity",
                arm=arm,
                context_id=context_id,
                context=context,
                label=label,
                prompt=source.prompt,
                public_payload=dict(source.public_payload),
                control_action=None,
                historical_arm="B2" if arm == "C1" else "B4",
            ))
    plan = CapacityPlan(
        contexts=tuple(by_id[cid][0] for cid in vlm_smoke.BASE_IDS),
        labels=tuple(by_id[cid][1] for cid in vlm_smoke.BASE_IDS),
        requests=tuple(requests),
    )
    validate_plan(plan)
    return plan


def validate_plan(plan: CapacityPlan) -> None:
    if len(plan.requests) != REQUEST_CAP:
        raise ValueError(f"plan must contain {REQUEST_CAP} requests")
    if len(plan.contexts) != 12 or len({item.context_id for item in plan.contexts}) != 12:
        raise ValueError("plan must contain 12 unique contexts")
    if len(plan.controls) != CONTROL_COUNT:
        raise ValueError("plan must contain exactly six positive controls")
    if [item.request_id for item in plan.requests[:CONTROL_COUNT]] != [f"P-{i:02d}" for i in range(1, 7)]:
        raise ValueError("the six positive controls must come first")
    if any(item.phase != "positive_control" for item in plan.requests[:CONTROL_COUNT]):
        raise ValueError("requests 1-6 must all be positive controls")
    if Counter(item.control_action for item in plan.controls) != Counter({action: 2 for action in CONTROL_ACTIONS}):
        raise ValueError("controls must contain two requests per action")
    for item in plan.controls:
        if item.context_id not in vlm_smoke.BASE_IDS:
            raise ValueError("control context is outside the frozen subset")
        if item.control_action not in item.context.feasible_actions():
            raise ValueError("control action is not feasible")
        if not item.prompt.endswith(CONTROL_PROMPT_FOOTER.format(action=item.control_action)):
            raise ValueError("control prompt does not end with the instructed action")
        if historical.NEUTRAL_FOOTER in item.prompt:
            raise ValueError("control prompt contains the neutral footer")
    for arm in CAPACITY_ARMS:
        arm_rows = plan.arm_requests(arm)
        if len(arm_rows) != 12 or {item.context_id for item in arm_rows} != set(vlm_smoke.BASE_IDS):
            raise ValueError(f"{arm} must contain each of the 12 contexts exactly once")
        for item in arm_rows:
            if historical.NEUTRAL_FOOTER not in item.prompt:
                raise ValueError(f"{arm} prompt must retain the neutral footer")
            if item.public_payload.get("context_id") != item.context_id:
                if arm == "C2":
                    raise ValueError("C2 public payload context mismatch")
    # Request order must alternate C1/C2 blocks, while every context appears once per arm.
    if [item.arm for item in plan.requests[CONTROL_COUNT:CONTROL_COUNT + 2]] != ["C1", "C2"]:
        raise ValueError("capacity blocks must alternate arm order")


def make_model_request(item: CapacityRequest) -> ModelRequest:
    return ModelRequest(
        model_id=MODEL_ID,
        prompt=item.prompt,
        image_hash="",
        history_hash="",
        available_actions=tuple(item.context.feasible_actions()),
        candidate_hash=sha256_json(list(item.context.candidate_rules)),
        decoding_seed=DECODING_SEED,
        max_new_tokens=MAX_NEW_TOKENS,
        prompt_version=(CONTROL_PROMPT_VERSION if item.phase == "positive_control" else PROMPT_VERSION),
        candidate_rules=tuple(item.context.candidate_rules),
        revision=REVISION,
        dtype="bfloat16",
        backend_id="",
        do_sample=False,
        device="cuda",
        input_mode="text",
        image=None,
    )


def manifest_record(item: CapacityRequest) -> dict[str, Any]:
    return {
        "request_index": item.request_index,
        "request_id": item.request_id,
        "phase": item.phase,
        "arm": item.arm,
        "context_id": item.context_id,
        "historical_arm": item.historical_arm,
        "control_action": item.control_action,
        "input_mode": "text",
        "prompt_version": (CONTROL_PROMPT_VERSION if item.phase == "positive_control" else PROMPT_VERSION),
        "prompt_sha256": sha256_text(item.prompt),
        "public_payload_sha256": sha256_json(dict(item.public_payload)),
        "feasible_actions": list(item.context.feasible_actions()),
        "candidate_rules": list(item.context.candidate_rules),
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": DECODING_SEED,
        "image_pixel_digest": None,
        "image_png_sha256": None,
        "image_size": None,
    }


def prompt_manifest(plan: CapacityPlan) -> dict[str, Any]:
    return {
        "version": SMOKE_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
        "control_prompt_version": CONTROL_PROMPT_VERSION,
        "neutral_footer": historical.NEUTRAL_FOOTER,
        "control_footer_template": CONTROL_PROMPT_FOOTER,
        "requests": [
            {
                "request_index": item.request_index,
                "request_id": item.request_id,
                "phase": item.phase,
                "arm": item.arm,
                "historical_arm": item.historical_arm,
                "control_action": item.control_action,
                "context_id": item.context_id,
                "prompt_sha256": sha256_text(item.prompt),
                "prompt": item.prompt,
            }
            for item in plan.requests
        ],
    }


def reference_payload(plan: CapacityPlan) -> dict[str, Any]:
    return {
        "version": REFERENCE_VERSION,
        "records": [
            {"context_id": context.context_id, "reference": asdict(label)}
            for context, label in zip(plan.contexts, plan.labels)
        ],
    }


def analysis_plan_payload() -> dict[str, Any]:
    return {
        "version": SCORER_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "request_cap": REQUEST_CAP,
        "design": {
            "positive_controls": 6,
            "capacity_arms": list(CAPACITY_ARMS),
            "contexts": 12,
            "request_cap": REQUEST_CAP,
            "controls_first": True,
        },
        "eligibility_per_arm": {
            "valid_min": 11,
            "optimal_min": 8,
            "correct_each_optimal_class": True,
            "non_constant": True,
            "mean_regret_strictly_below_always_commit": True,
        },
        "control_gate": "all six instructed actions must be valid and exact before C1/C2",
        "primary_capacity_arm": "C2",
        "secondary_capacity_arm": "C1",
        "paired_unit": "context_id",
        "comparators": ["historical_3b_B2", "historical_3b_B4", "always_commit", "information_gain"],
        "confirmatory": False,
        "development_subset_previously_exposed": True,
        "rgb_input": False,
        "quantization": False,
    }


def runtime_contract() -> dict[str, Any]:
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa",
        "device": "cuda",
        "local_files_only": True,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": DECODING_SEED,
        "training": False,
        "fine_tuning": False,
        "quantization": None,
        "offload": None,
        "model_substitution": False,
        "image_inputs": False,
        "single_gpu": True,
        "minimum_gpu_memory_bytes": 19 * 1024 ** 3,
        "minimum_cuda_capability_major": 8,
    }


def control_outcomes(records: Sequence[Mapping[str, Any]], plan: CapacityPlan) -> dict[str, Any]:
    by_id = {row["request_id"]: row for row in records}
    rows: list[dict[str, Any]] = []
    for item in plan.controls:
        parsed = by_id.get(item.request_id)
        if parsed is None:
            rows.append({
                "request_id": item.request_id,
                "control_action": item.control_action,
                "context_id": item.context_id,
                "selected_action": None,
                "valid": False,
                "fallback": True,
                "passed": False,
                "missing": True,
            })
            continue
        selected = str(parsed.get("selected_action", ""))
        valid = bool(parsed.get("valid", False)) and not bool(parsed.get("fallback", False))
        passed = valid and selected == item.control_action
        rows.append({
            "request_id": item.request_id,
            "control_action": item.control_action,
            "context_id": item.context_id,
            "selected_action": selected,
            "valid": valid,
            "fallback": bool(parsed.get("fallback", False)),
            "passed": passed,
            "missing": False,
        })
    return {
        "n": len(rows),
        "passed_count": sum(row["passed"] for row in rows),
        "all_passed": len(rows) == CONTROL_COUNT and all(row["passed"] for row in rows),
        "rows": rows,
    }


def baseline_diagnostics(plan: CapacityPlan) -> dict[str, Any]:
    library = vlm_smoke.subset_library(plan.contexts, plan.labels)
    result: dict[str, Any] = {}
    for name in ("always_commit", "always_probe", "random_valid", "information_gain", "exact"):
        predictions = baseline_predictions(library, name, seed=DECODING_SEED)
        scores = score_decisions(library, predictions)
        n = len(scores)
        result[name] = {
            "n": n,
            "optimal_action_accuracy": sum(score.optimal for score in scores) / n,
            "mean_regret": sum(score.regret for score in scores) / n,
            "max_regret": max(score.regret for score in scores),
            "tool_selection_accuracy": (
                sum(bool(score.probe_target_correct) for score in scores if score.probe_target_correct is not None)
                / sum(1 for score in scores if score.probe_target_correct is not None)
            ) if any(score.probe_target_correct is not None for score in scores) else None,
        }
    return result


def score_capacity_arm(records: Sequence[Mapping[str, Any]], plan: CapacityPlan, arm: str, *, baselines: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if arm not in CAPACITY_ARMS:
        raise ValueError(f"unknown capacity arm: {arm}")
    summary = vlm_smoke.score_records(records, plan, kind="base", arm=arm)
    summary["arm"] = arm
    summary["historical_arm"] = "B2" if arm == "C1" else "B4"
    summary["optimal_class_accuracy"] = historical._action_class_rows(summary["details"])
    if baselines is not None:
        always = baselines["always_commit"]
        info = baselines["information_gain"]
        criteria = {
            "valid_at_least_11": int(summary["valid_count"]) >= 11,
            "optimal_at_least_8": sum(bool(row["optimal"]) for row in summary["details"]) >= 8,
            "correct_each_optimal_class": all(
                int(row["correct"]) >= 1 for row in summary["optimal_class_accuracy"].values()
            ),
            "non_constant": len(summary["distinct_valid_actions"]) >= 2,
            "mean_regret_below_always_commit": float(summary["mean_regret_all"]) < float(always["mean_regret"]),
        }
        summary["eligibility"] = criteria
        summary["eligible_for_capacity_followup"] = all(criteria.values())
        summary["comparison_to_always_commit"] = {
            "mean_regret_delta": float(summary["mean_regret_all"]) - float(always["mean_regret"]),
            "accuracy_delta": float(summary["optimal_action_accuracy_all"]) - float(always["optimal_action_accuracy"]),
        }
        summary["comparison_to_information_gain"] = {
            "mean_regret_delta": float(summary["mean_regret_all"]) - float(info["mean_regret"]),
            "accuracy_delta": float(summary["optimal_action_accuracy_all"]) - float(info["optimal_action_accuracy"]),
        }
    return summary


def paired_capacity_comparison(plan: CapacityPlan, summaries: Mapping[str, Any], comparator: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"pairs": {}}
    for arm, old_arm in (("C1", "B2"), ("C2", "B4")):
        rows = []
        new_by_id = {row["context_id"]: row for row in summaries[arm]["details"]}
        old_by_id = {row["context_id"]: row for row in comparator[old_arm]["details"]}
        for context_id in vlm_smoke.BASE_IDS:
            new = new_by_id[context_id]
            old = old_by_id[context_id]
            rows.append({
                "context_id": context_id,
                "best_action": new["best_action"],
                "new_action": new["selected_action"],
                "old_action": old["selected_action"],
                "new_optimal": bool(new["optimal"]),
                "old_optimal": bool(old["optimal"]),
                "new_regret": float(new["regret"]),
                "old_regret": float(old["regret"]),
                "action_changed": new["selected_action"] != old["selected_action"],
                "accuracy_delta": int(bool(new["optimal"])) - int(bool(old["optimal"])),
                "regret_delta": float(new["regret"]) - float(old["regret"]),
            })
        n = len(rows)
        result["pairs"][f"{arm}_vs_{old_arm}"] = {
            "n": n,
            "action_change_count": sum(row["action_changed"] for row in rows),
            "new_accuracy": sum(row["new_optimal"] for row in rows) / n,
            "old_accuracy": sum(row["old_optimal"] for row in rows) / n,
            "accuracy_delta_new_minus_old": sum(row["accuracy_delta"] for row in rows) / n,
            "new_mean_regret": sum(row["new_regret"] for row in rows) / n,
            "old_mean_regret": sum(row["old_regret"] for row in rows) / n,
            "mean_regret_delta_new_minus_old": sum(row["regret_delta"] for row in rows) / n,
            "rows": rows,
        }
    return result


def historical_comparator_scores(plan: CapacityPlan, old_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    library = vlm_smoke.subset_library(plan.contexts, plan.labels)
    result: dict[str, Any] = {}
    for old_arm in ("B2", "B4"):
        rows = [row for row in old_records if row.get("arm") == old_arm]
        if len(rows) != 12:
            raise ValueError(f"{old_arm}: expected 12 historical comparator rows, got {len(rows)}")
        predictions = [
            DecisionPrediction(
                context_id=str(row["context_id"]),
                action=str(row["selected_action"]),
                fallback=bool(row.get("fallback", False)) or not bool(row.get("valid", False)),
            )
            for row in rows
        ]
        scores = score_decisions(library, predictions)
        details = []
        for item, score in zip(rows, scores):
            details.append({
                "context_id": score.context_id,
                "selected_action": score.predicted_action,
                "valid": bool(item.get("valid", False)) and not bool(item.get("fallback", False)),
                "optimal": bool(score.optimal),
                "regret": float(score.regret),
                "best_action": plan.labels[[c.context_id for c in plan.contexts].index(score.context_id)].best_action,
            })
        n = len(details)
        result[old_arm] = {
            "n": n,
            "valid_count": sum(row["valid"] for row in details),
            "optimal_action_accuracy_all": sum(row["optimal"] for row in details) / n,
            "mean_regret_all": sum(row["regret"] for row in details) / n,
            "action_counts": {action: sum(row["selected_action"] == action for row in details) for action in ACTIONS},
            "details": details,
        }
    return result


def build_checkpoint_manifest(snapshot: str | Path) -> dict[str, Any]:
    snapshot = Path(snapshot).resolve()
    if snapshot.name != REVISION:
        raise ValueError(f"snapshot basename is {snapshot.name!r}, expected {REVISION!r}")
    files = []
    for name in CHECKPOINT_FILES:
        path = snapshot / name
        if not path.is_file():
            raise FileNotFoundError(f"frozen checkpoint file missing: {path}")
        files.append({"path": name, "size_bytes": int(path.stat().st_size), "sha256": file_sha256(path)})
    actual = sorted(path.name for path in snapshot.iterdir() if path.is_file())
    if actual != sorted(CHECKPOINT_FILES):
        raise ValueError(f"unexpected snapshot file set: {actual}")
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_files = sorted(set(index.get("weight_map", {}).values()))
    expected_weights = [name for name in CHECKPOINT_FILES if name.endswith(".safetensors")]
    if weight_files != expected_weights:
        raise ValueError(f"index weight files {weight_files} != {expected_weights}")
    total_bytes = sum(item["size_bytes"] for item in files)
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "snapshot_path": str(snapshot),
        "download_source": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
        "config_model_type": config.get("model_type"),
        "config_architectures": config.get("architectures"),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
        "aggregate_sha256": "sha256:" + hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
    }


def verify_checkpoint_manifest(manifest: Mapping[str, Any], *, hash_files: bool = True) -> None:
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION:
        raise ValueError("checkpoint manifest model/revision mismatch")
    snapshot = Path(manifest["snapshot_path"])
    if snapshot.name != REVISION or not snapshot.is_dir():
        raise ValueError(f"checkpoint snapshot unavailable: {snapshot}")
    files = manifest.get("files", [])
    if [item["path"] for item in files] != list(CHECKPOINT_FILES):
        raise ValueError("checkpoint manifest file order/set mismatch")
    actual = sorted(path.name for path in snapshot.iterdir() if path.is_file())
    if actual != sorted(CHECKPOINT_FILES):
        raise ValueError(f"checkpoint snapshot file set changed: {actual}")
    total_bytes = 0
    for item in files:
        path = snapshot / item["path"]
        size = int(path.stat().st_size)
        if size != item["size_bytes"]:
            raise ValueError(f"checkpoint size mismatch: {item['path']}")
        total_bytes += size
        if hash_files and file_sha256(path) != item["sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {item['path']}")
    if total_bytes != manifest["total_bytes"]:
        raise ValueError("checkpoint total bytes mismatch")
    aggregate = "sha256:" + hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    if aggregate != manifest["aggregate_sha256"]:
        raise ValueError("checkpoint aggregate hash mismatch")


def freeze_artifacts(plan: CapacityPlan, out_dir: Path, *, checkpoint_manifest: Mapping[str, Any], protocol_path: Path, source_paths_: Sequence[Path]) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "prompt_manifest.json", prompt_manifest(plan))
    write_jsonl(out_dir / "prompts.jsonl", [
        {"request_index": item.request_index, "request_id": item.request_id, "phase": item.phase, "arm": item.arm, "context_id": item.context_id, "prompt_sha256": sha256_text(item.prompt), "prompt": item.prompt}
        for item in plan.requests
    ])
    write_jsonl(out_dir / "public_payloads.jsonl", [
        {"request_id": item.request_id, "public_payload_sha256": sha256_json(dict(item.public_payload)), "public_payload": dict(item.public_payload)}
        for item in plan.requests
    ])
    write_json(out_dir / "request_manifest.json", [manifest_record(item) for item in plan.requests])
    write_json(out_dir / "reference_labels.json", reference_payload(plan))
    write_json(out_dir / "analysis_plan.json", analysis_plan_payload())
    write_json(out_dir / "model_runtime.json", runtime_contract())
    write_json(out_dir / "checkpoint_manifest.json", dict(checkpoint_manifest))
    write_json(out_dir / "controls.json", {
        "n": CONTROL_COUNT,
        "gate": "all six must be valid and exact before any C1/C2 call",
        "rows": [
            {"request_id": item.request_id, "context_id": item.context_id, "control_action": item.control_action, "prompt_sha256": sha256_text(item.prompt)}
            for item in plan.controls
        ],
    })
    source_hashes: dict[str, str] = {}
    for path in source_paths_:
        path = Path(path).resolve()
        key = path.relative_to(Path.cwd().resolve()).as_posix() if path.is_relative_to(Path.cwd().resolve()) else path.as_posix()
        source_hashes[key] = file_sha256(path)
    freeze = {
        "version": SMOKE_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_hashes": source_hashes,
        "request_manifest_sha256": file_sha256(out_dir / "request_manifest.json"),
        "prompt_manifest_sha256": file_sha256(out_dir / "prompt_manifest.json"),
        "prompts_sha256": file_sha256(out_dir / "prompts.jsonl"),
        "public_payloads_sha256": file_sha256(out_dir / "public_payloads.jsonl"),
        "reference_labels_sha256": file_sha256(out_dir / "reference_labels.json"),
        "analysis_plan_sha256": file_sha256(out_dir / "analysis_plan.json"),
        "model_runtime_sha256": file_sha256(out_dir / "model_runtime.json"),
        "checkpoint_manifest_sha256": file_sha256(out_dir / "checkpoint_manifest.json"),
        "controls_sha256": file_sha256(out_dir / "controls.json"),
        "protocol_sha256": file_sha256(protocol_path),
        "context_ids": list(vlm_smoke.BASE_IDS),
        "request_count": len(plan.requests),
        "request_cap": REQUEST_CAP,
        "positive_controls": CONTROL_COUNT,
        "capacity_arms": list(CAPACITY_ARMS),
        "prompt_version": PROMPT_VERSION,
        "control_prompt_version": CONTROL_PROMPT_VERSION,
        "parser_version": PARSER_VERSION,
        "scorer_version": SCORER_VERSION,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding_seed": DECODING_SEED,
        "do_sample": False,
    }
    write_json(out_dir / "freeze.json", freeze)
    (out_dir / "freeze.sha256").write_bytes((file_sha256(out_dir / "freeze.json") + "\n").encode("utf-8"))
    return freeze


def verify_freeze(out_dir: Path, *, source_paths_: Sequence[Path] | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir)
    freeze = json.loads((out_dir / "freeze.json").read_text(encoding="utf-8"))
    expected = {
        "request_manifest_sha256": out_dir / "request_manifest.json",
        "prompt_manifest_sha256": out_dir / "prompt_manifest.json",
        "prompts_sha256": out_dir / "prompts.jsonl",
        "public_payloads_sha256": out_dir / "public_payloads.jsonl",
        "reference_labels_sha256": out_dir / "reference_labels.json",
        "analysis_plan_sha256": out_dir / "analysis_plan.json",
        "model_runtime_sha256": out_dir / "model_runtime.json",
        "checkpoint_manifest_sha256": out_dir / "checkpoint_manifest.json",
        "controls_sha256": out_dir / "controls.json",
    }
    for key, path in expected.items():
        if file_sha256(path) != freeze[key]:
            raise ValueError(f"frozen hash mismatch for {key}")
    if source_paths_ is not None:
        normalized = {str(key).replace(chr(92), "/"): value for key, value in freeze["source_hashes"].items()}
        for path in source_paths_:
            path = Path(path).resolve()
            key = path.relative_to(Path.cwd().resolve()).as_posix() if path.is_relative_to(Path.cwd().resolve()) else path.as_posix()
            if normalized.get(key) != file_sha256(path):
                raise ValueError(f"source changed after freeze: {key}")
    if (out_dir / "freeze.sha256").read_text(encoding="utf-8").strip() != file_sha256(out_dir / "freeze.json"):
        raise ValueError("freeze.sha256 mismatch")
    return freeze


def load_historical_comparators(path: str | Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    result = [row for row in rows if row.get("arm") in ("B2", "B4")]
    if len(result) != 24:
        raise ValueError(f"expected 24 historical B2/B4 rows, got {len(result)}")
    return result
