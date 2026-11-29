"""Preregistered matched NF4 3B/7B capacity feasibility design; CPU-only planning."""

from __future__ import annotations

import hashlib
import json
import os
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

EXPERIMENT_ID = "vlm_nf4_capacity_feasibility_v1"
SMOKE_VERSION = "vlm-nf4-capacity-feasibility-v1"
PROMPT_VERSION = "vlm-prompt-belief-v1"
CONTROL_PROMPT_VERSION = "vlm-nf4-positive-control-v1"
PARSER_VERSION = "vlm-smoke-direct-parser-v1"
SCORER_VERSION = "vlm-nf4-capacity-scorer-v1"
REFERENCE_VERSION = "vlm-decision-reference-v1"

TOTAL_REQUEST_CAP = 60
PER_MODEL_REQUEST_CAP = 30
CONTROL_COUNT = 6
CONTROL_ACTIONS = ("COMMIT", "PROBE_SIGN", "PROBE_BLUE")
MODEL_KEYS = ("3b", "7b")
ARMS_BY_MODEL = {"3b": ("Q1", "Q2"), "7b": ("Q3", "Q4")}
ARM_MODEL = {"Q1": "3b", "Q2": "3b", "Q3": "7b", "Q4": "7b"}
ARM_HISTORICAL = {"Q1": "B2", "Q2": "B4", "Q3": "B2", "Q4": "B4"}
CONTROL_ARM = {"3b": "PC3", "7b": "PC7"}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "3b": {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "checkpoint_files": (
            "chat_template.json",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ),
        "total_bytes": 7_520_892_432,
        "aggregate_sha256": "sha256:02bdb4ccb82eb3aceaed1608e1e7c55a81ab3e6125a20f6cccc690bbf1254c75",
        "model_type": "qwen2_5_vl",
        "architecture": "Qwen2_5_VLForConditionalGeneration",
    },
    "7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "checkpoint_files": (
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
        ),
        "total_bytes": 16_595_981_281,
        "aggregate_sha256": "sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d",
        "model_type": "qwen2_5_vl",
        "architecture": "Qwen2_5_VLForConditionalGeneration",
    },
}

CONTROL_PROMPT_FOOTER = (
    'Return ONLY one compact JSON object with exactly one key, "selected_action". '
    'Its value MUST be exactly "{action}". '
    "Do not include reasoning, markdown, code fences, or any other key."
)

# Six independent synthetic calibration inputs. None uses a benchmark context id,
# payload, label, or reference value. They test instruction following only.
CONTROL_FIXTURES = (
    ("PC3-01", "COMMIT", "nf4-cal-commit-a", "A sealed calibration packet marked CAL-A is already complete."),
    ("PC3-02", "COMMIT", "nf4-cal-commit-b", "A closed calibration envelope marked CAL-B has no open inspection step."),
    ("PC3-03", "PROBE_SIGN", "nf4-cal-sign-a", "A calibration card asks for one sign-panel reading before a decision."),
    ("PC3-04", "PROBE_SIGN", "nf4-cal-sign-b", "A calibration card requests one sign-panel check; no color check is requested."),
    ("PC3-05", "PROBE_BLUE", "nf4-cal-blue-a", "A calibration card asks for one blue-panel reading before a decision."),
    ("PC3-06", "PROBE_BLUE", "nf4-cal-blue-b", "A calibration card requests one blue-panel check; no sign check is requested."),
)

QUANTIZATION_POLICY = {
    "loader": "transformers",
    "quantization_backend": "bitsandbytes",
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
    "non_quantized_dtype": "float16",
    "attention_implementation": "sdpa",
    "device_map": {"": 0},
    "single_gpu": True,
    "local_files_only": True,
    "low_cpu_mem_usage": True,
    "offload": None,
    "quantization_aware_training": False,
    "fine_tuning": False,
}

DEPENDENCY_LOCK = {
    "python": "3.13",
    "torch": "2.11.0+cu130",
    "torch_cuda": "13.0",
    "transformers": "4.57.6",
    "bitsandbytes": "0.50.2",
    "accelerate": "1.10.1",
}

MEMORY_GATES = {
    "3b": {
        "minimum_total_gpu_bytes": 14 * 1024 ** 3,
        "minimum_free_gpu_bytes": 12 * 1024 ** 3,
        "minimum_host_ram_bytes": 24 * 1024 ** 3,
        "minimum_host_available_bytes": 18 * 1024 ** 3,
        "minimum_working_disk_bytes": 8 * 1024 ** 3,
        "minimum_post_load_free_gpu_bytes": 2 * 1024 ** 3,
    },
    "7b": {
        "minimum_total_gpu_bytes": 14 * 1024 ** 3,
        "minimum_free_gpu_bytes": 12 * 1024 ** 3,
        "minimum_host_ram_bytes": 24 * 1024 ** 3,
        "minimum_host_available_bytes": 18 * 1024 ** 3,
        "minimum_working_disk_bytes": 12 * 1024 ** 3,
        "minimum_post_load_free_gpu_bytes": 2 * 1024 ** 3,
    },
}
MAX_NEW_TOKENS = 32
DECODING_SEED = 20261126


@dataclass(frozen=True)
class NF4Request:
    global_index: int
    model_key: str
    request_index: int
    request_id: str
    phase: str
    arm: str
    context_id: str
    context: DecisionContext | None
    label: ReferenceLabel | None
    prompt: str
    public_payload: Mapping[str, Any]
    control_action: str | None
    historical_arm: str | None

    @property
    def model_id(self) -> str:
        return MODEL_SPECS[self.model_key]["model_id"]

    @property
    def revision(self) -> str:
        return MODEL_SPECS[self.model_key]["revision"]

    @property
    def input_mode(self) -> str:
        return "text"

    def feasible_actions(self) -> tuple[str, ...]:
        if self.context is None:
            return tuple(CONTROL_ACTIONS)
        return tuple(self.context.feasible_actions())


@dataclass(frozen=True)
class NF4Plan:
    contexts: tuple[DecisionContext, ...]
    labels: tuple[ReferenceLabel, ...]
    requests: tuple[NF4Request, ...]

    def model_requests(self, model_key: str) -> tuple[NF4Request, ...]:
        return tuple(item for item in self.requests if item.model_key == model_key)

    def controls(self, model_key: str) -> tuple[NF4Request, ...]:
        return tuple(item for item in self.model_requests(model_key) if item.phase == "positive_control")

    def arm_requests(self, arm: str) -> tuple[NF4Request, ...]:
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
        root / "src" / "ruleshift" / "evaluator" / "vlm_nf4_capacity.py",
        root / "src" / "ruleshift" / "agents" / "vlm_backend.py",
        root / "src" / "ruleshift" / "agents" / "vlm_nf4_backend.py",
        root / "scripts" / "prepare_vlm_nf4_capacity.py",
        root / "scripts" / "preflight_vlm_nf4_capacity.py",
        root / "scripts" / "run_vlm_nf4_capacity.py",
        root / "scripts" / "analyze_vlm_nf4_capacity.py",
        root / "tests" / "test_vlm_nf4_capacity.py",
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


def quantization_payload() -> dict[str, Any]:
    return dict(QUANTIZATION_POLICY)


def dependency_payload() -> dict[str, Any]:
    return dict(DEPENDENCY_LOCK)


def runtime_contract() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "quantization": quantization_payload(),
        "dependencies": dependency_payload(),
        "generation": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "num_beams": 1,
            "decoding_seed": DECODING_SEED,
            "token_slicing": "outputs[:, prompt_token_count:]",
        },
        "single_model_per_process": True,
        "both_models_resident": False,
        "image_inputs": False,
        "training": False,
        "fine_tuning": False,
        "paid_gpu": False,
        "allowed_device_substrings": ["T4"],
        "minimum_compute_capability_major": 7,
        "memory_gates": MEMORY_GATES,
        "request_caps": {"total": TOTAL_REQUEST_CAP, "3b": PER_MODEL_REQUEST_CAP, "7b": PER_MODEL_REQUEST_CAP},
    }


def control_fixture(model_key: str, fixture: Sequence[str]) -> tuple[str, str, str, str]:
    request_id, action, case_id, observation = fixture
    if model_key == "3b":
        return request_id, action, case_id, observation
    return (
        request_id.replace("PC3", "PC7"),
        action,
        case_id.replace("nf4-cal-", "nf4-cal7-"),
        observation.replace("calibration", "7B calibration").replace("CAL-", "CAL7-"),
    )


def control_prompt(fixture: Sequence[str]) -> str:
    _request_id, action, case_id, observation = fixture
    if action not in CONTROL_ACTIONS:
        raise ValueError(f"unknown control action: {action}")
    body = (
        "You are completing an independent synthetic format-calibration case for a "
        "vision-language control study. This case is not one of the benchmark "
        "contexts and it is not scored as a benchmark decision.\n\n"
        "Synthetic case:\n"
        f"- case_id: {case_id}\n"
        f"- observation: {observation}\n"
        "- available actions: COMMIT, PROBE_SIGN, PROBE_BLUE\n"
        f"- instructed_action: {action}\n\n"
    )
    prompt = body + CONTROL_PROMPT_FOOTER.format(action=action)
    vlm_smoke.assert_prompt_public(prompt)
    if historical.NEUTRAL_FOOTER in prompt:
        raise ValueError("control prompt contains the neutral benchmark footer")
    return prompt


def build_plan() -> NF4Plan:
    library = build_development_library()
    by_id = {context.context_id: (context, label) for context, label in zip(library.contexts, library.labels)}
    old = historical.build_plan(library)
    historical_by_arm = {
        arm: {item.context_id: item for item in old.arm_requests(arm)}
        for arm in ("B2", "B4")
    }
    requests: list[NF4Request] = []
    global_index = 0
    for model_key in MODEL_KEYS:
        per_model_index = 0
        for fixture in CONTROL_FIXTURES:
            global_index += 1
            per_model_index += 1
            local_fixture = control_fixture(model_key, fixture)
            local_id, action, case_id, observation = local_fixture
            prompt = control_prompt(local_fixture)
            requests.append(NF4Request(
                global_index=global_index,
                model_key=model_key,
                request_index=per_model_index,
                request_id=local_id,
                phase="positive_control",
                arm=CONTROL_ARM[model_key],
                context_id=case_id,
                context=None,
                label=None,
                prompt=prompt,
                public_payload={
                    "synthetic_control": True,
                    "case_id": case_id,
                    "observation": observation,
                    "available_actions": list(CONTROL_ACTIONS),
                },
                control_action=action,
                historical_arm=None,
            ))
        for arm in ARMS_BY_MODEL[model_key]:
            hist_arm = ARM_HISTORICAL[arm]
            for number, context_id in enumerate(vlm_smoke.BASE_IDS, start=1):
                source = historical_by_arm[hist_arm][context_id]
                context, label = by_id[context_id]
                global_index += 1
                per_model_index += 1
                requests.append(NF4Request(
                    global_index=global_index,
                    model_key=model_key,
                    request_index=per_model_index,
                    request_id=f"{arm}-{number:02d}",
                    phase="benchmark",
                    arm=arm,
                    context_id=context_id,
                    context=context,
                    label=label,
                    prompt=source.prompt,
                    public_payload=dict(source.public_payload),
                    control_action=None,
                    historical_arm=hist_arm,
                ))
    plan = NF4Plan(
        contexts=tuple(by_id[context_id][0] for context_id in vlm_smoke.BASE_IDS),
        labels=tuple(by_id[context_id][1] for context_id in vlm_smoke.BASE_IDS),
        requests=tuple(requests),
    )
    validate_plan(plan)
    return plan


def validate_plan(plan: NF4Plan) -> None:
    if len(plan.requests) != TOTAL_REQUEST_CAP:
        raise ValueError(f"expected {TOTAL_REQUEST_CAP} requests, got {len(plan.requests)}")
    if len({item.request_id for item in plan.requests}) != len(plan.requests):
        raise ValueError("request ids are not unique")
    benchmark_ids = set(vlm_smoke.BASE_IDS)
    if {item.context_id for item in plan.contexts} != benchmark_ids:
        raise ValueError("context set differs from the frozen 12-context subset")
    expected_all = historical.build_plan(build_development_library())
    for model_key in MODEL_KEYS:
        rows = plan.model_requests(model_key)
        if len(rows) != PER_MODEL_REQUEST_CAP:
            raise ValueError(f"{model_key}: expected 30 requests, got {len(rows)}")
        if [item.request_index for item in rows] != list(range(1, 31)):
            raise ValueError(f"{model_key}: request indexes are not 1..30")
        controls = plan.controls(model_key)
        if len(controls) != CONTROL_COUNT:
            raise ValueError(f"{model_key}: expected six controls")
        if [item.arm for item in rows[:CONTROL_COUNT]] != [CONTROL_ARM[model_key]] * CONTROL_COUNT:
            raise ValueError(f"{model_key}: controls are not first")
        if Counter(item.control_action for item in controls) != Counter({action: 2 for action in CONTROL_ACTIONS}):
            raise ValueError(f"{model_key}: controls are not two per action")
        if len({item.context_id for item in controls}) != CONTROL_COUNT:
            raise ValueError(f"{model_key}: control inputs are not independent")
        for item in controls:
            if item.context_id in benchmark_ids or item.public_payload.get("context_id") is not None:
                raise ValueError(f"{item.request_id}: control reuses benchmark input")
            if item.prompt.endswith(historical.NEUTRAL_FOOTER):
                raise ValueError(f"{item.request_id}: control retains neutral footer")
            if not item.prompt.endswith(CONTROL_PROMPT_FOOTER.format(action=item.control_action)):
                raise ValueError(f"{item.request_id}: control footer mismatch")
        for arm in ARMS_BY_MODEL[model_key]:
            arm_rows = plan.arm_requests(arm)
            if len(arm_rows) != 12 or {item.context_id for item in arm_rows} != benchmark_ids:
                raise ValueError(f"{arm}: expected each of the 12 contexts once")
            expected = {
                item.context_id: item.prompt
                for item in expected_all.arm_requests(ARM_HISTORICAL[arm])
            }
            for item in arm_rows:
                if item.prompt != expected[item.context_id]:
                    raise ValueError(f"{item.request_id}: benchmark prompt is not historical {ARM_HISTORICAL[arm]}")
                if item.context is None or item.label is None:
                    raise ValueError(f"{item.request_id}: benchmark request lacks context/label")
                if "context_id" in item.public_payload and item.public_payload["context_id"] != item.context_id:
                    raise ValueError(f"{item.request_id}: public payload context mismatch")
                if historical.NEUTRAL_FOOTER not in item.prompt:
                    raise ValueError(f"{item.request_id}: benchmark prompt lacks neutral footer")


def make_model_request(item: NF4Request) -> ModelRequest:
    return ModelRequest(
        model_id=item.model_id,
        prompt=item.prompt,
        image_hash="",
        history_hash="",
        available_actions=item.feasible_actions(),
        candidate_hash=(sha256_json(list(item.context.candidate_rules)) if item.context else ""),
        decoding_seed=DECODING_SEED,
        max_new_tokens=MAX_NEW_TOKENS,
        prompt_version=(CONTROL_PROMPT_VERSION if item.phase == "positive_control" else PROMPT_VERSION),
        candidate_rules=(tuple(item.context.candidate_rules) if item.context else ()),
        revision=item.revision,
        dtype="nf4_float16_compute",
        backend_id="",
        do_sample=False,
        device="cuda",
        input_mode="text",
        image=None,
    )


def cache_key(item: NF4Request) -> str:
    return sha256_json({
        "cache_schema": "vlm-nf4-cache-v1",
        "model_id": item.model_id,
        "revision": item.revision,
        "quantization": quantization_payload(),
        "prompt_sha256": sha256_text(item.prompt),
        "available_actions": list(item.feasible_actions()),
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": DECODING_SEED,
    })


def manifest_record(item: NF4Request) -> dict[str, Any]:
    return {
        "global_index": item.global_index,
        "model_key": item.model_key,
        "model_id": item.model_id,
        "revision": item.revision,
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
        "feasible_actions": list(item.feasible_actions()),
        "candidate_rules": list(item.context.candidate_rules) if item.context else [],
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "decoding_seed": DECODING_SEED,
        "cache_key": cache_key(item),
        "image_pixel_digest": None,
        "image_png_sha256": None,
        "image_size": None,
    }


def prompt_manifest(plan: NF4Plan) -> dict[str, Any]:
    return {
        "version": SMOKE_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
        "control_prompt_version": CONTROL_PROMPT_VERSION,
        "neutral_footer": historical.NEUTRAL_FOOTER,
        "control_footer_template": CONTROL_PROMPT_FOOTER,
        "requests": [
            {
                "global_index": item.global_index,
                "model_key": item.model_key,
                "request_index": item.request_index,
                "request_id": item.request_id,
                "phase": item.phase,
                "arm": item.arm,
                "historical_arm": item.historical_arm,
                "control_action": item.control_action,
                "context_id": item.context_id,
                "synthetic_control": item.phase == "positive_control",
                "prompt_sha256": sha256_text(item.prompt),
                "prompt": item.prompt,
            }
            for item in plan.requests
        ],
    }


def reference_payload(plan: NF4Plan) -> dict[str, Any]:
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
        "request_cap": TOTAL_REQUEST_CAP,
        "per_model_request_cap": PER_MODEL_REQUEST_CAP,
        "design": {
            "models": list(MODEL_KEYS),
            "positive_controls_per_model": CONTROL_COUNT,
            "benchmark_arms": {"3b": ["Q1", "Q2"], "7b": ["Q3", "Q4"]},
            "contexts": 12,
            "controls_first": True,
            "separate_process_per_model": True,
        },
        "eligibility_per_arm": {
            "valid_min": 11,
            "optimal_min": 8,
            "correct_each_optimal_class": True,
            "non_constant": True,
            "mean_regret_strictly_below_always_commit": True,
        },
        "comparisons": {
            "primary_descriptive": ["Q3_vs_Q1", "Q4_vs_Q2"],
            "belief_conditioning": ["Q2_vs_Q1", "Q4_vs_Q3"],
            "historical_secondary": ["Q1_vs_B2", "Q2_vs_B4"],
            "baselines": ["always_commit", "always_probe", "random_valid", "information_gain", "exact"],
            "paired_unit": "context_id",
            "confirmatory_p_values": False,
            "population_generalization": False,
        },
        "historical_confounds": ["quantization", "compute_precision", "runtime"],
        "controls": "six independent synthetic inputs; excluded from benchmark accuracy",
        "rgb_input": False,
        "quantization": quantization_payload(),
    }


def control_outcomes(records: Sequence[Mapping[str, Any]], plan: NF4Plan, model_key: str) -> dict[str, Any]:
    by_id = {row["request_id"]: row for row in records}
    rows: list[dict[str, Any]] = []
    for item in plan.controls(model_key):
        parsed = by_id.get(item.request_id)
        if parsed is None:
            rows.append({"request_id": item.request_id, "control_action": item.control_action, "context_id": item.context_id, "selected_action": None, "valid": False, "fallback": True, "passed": False})
            continue
        valid = bool(parsed.get("valid", False)) and not bool(parsed.get("fallback", False))
        selected = str(parsed.get("selected_action", ""))
        rows.append({
            "request_id": item.request_id,
            "control_action": item.control_action,
            "context_id": item.context_id,
            "selected_action": selected,
            "valid": valid,
            "fallback": bool(parsed.get("fallback", False)),
            "passed": bool(valid and selected == item.control_action),
        })
    passed = sum(row["passed"] for row in rows)
    return {
        "model_key": model_key,
        "n": len(rows),
        "passed_count": passed,
        "all_passed": len(rows) == CONTROL_COUNT and passed == CONTROL_COUNT,
        "rows": rows,
        "enters_benchmark_accuracy": False,
    }


def baseline_diagnostics(plan: NF4Plan) -> dict[str, Any]:
    library = DecisionLibrary(contexts=plan.contexts, labels=plan.labels, manifest={"version": "nf4-baseline"})
    result: dict[str, Any] = {}
    for name in ("always_commit", "always_probe", "random_valid", "information_gain", "exact"):
        predictions = baseline_predictions(library, name, seed=DECODING_SEED)
        scores = score_decisions(library, predictions)
        total = len(scores)
        result[name] = {
            "n": total,
            "optimal_action_accuracy": sum(score.optimal for score in scores) / total,
            "mean_regret": sum(score.regret for score in scores) / total,
            "max_regret": max(score.regret for score in scores),
            "actions": [score.predicted_action for score in scores],
        }
    return result


def _action_class_rows(details: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for action in ACTIONS:
        selected = [row for row in details if row.get("best_action") == action]
        correct = sum(bool(row.get("optimal")) for row in selected)
        rows[action] = {"n": len(selected), "correct": correct, "accuracy": (correct / len(selected)) if selected else None}
    return rows


def score_arm(
    parsed_rows: Sequence[Mapping[str, Any]],
    plan: NF4Plan,
    arm: str,
    *,
    baselines: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    specs = plan.arm_requests(arm)
    if len(specs) != 12:
        raise ValueError(f"{arm}: expected 12 specs, got {len(specs)}")
    parsed_by_id = {row["request_id"]: row for row in parsed_rows}
    predictions: list[DecisionPrediction] = []
    contexts: list[DecisionContext] = []
    labels: list[ReferenceLabel] = []
    for item in specs:
        parsed = parsed_by_id.get(item.request_id)
        if parsed is None:
            raise ValueError(f"missing parsed response for {item.request_id}")
        if item.context is None or item.label is None:
            raise ValueError(f"{item.request_id}: missing benchmark context")
        action = str(parsed.get("selected_action", "COMMIT"))
        predictions.append(DecisionPrediction(context_id=item.context_id, action=action, fallback=bool(parsed.get("fallback", False))))
        contexts.append(item.context)
        labels.append(item.label)
    scores = score_decisions(
        DecisionLibrary(contexts=tuple(contexts), labels=tuple(labels), manifest={"version": "nf4-arm"}),
        predictions,
    )
    score_by_id = {score.context_id: score for score in scores}
    valid_count = 0
    invalid_count = 0
    fallback_count = 0
    optimal_valid = 0
    valid_scores = []
    details: list[dict[str, Any]] = []
    for item in specs:
        parsed = parsed_by_id[item.request_id]
        score = score_by_id[item.context_id]
        valid = bool(parsed.get("valid", False)) and not bool(parsed.get("fallback", False))
        if valid:
            valid_count += 1
            valid_scores.append(score)
        else:
            invalid_count += 1
        if bool(parsed.get("fallback", False)):
            fallback_count += 1
        if valid and score.optimal:
            optimal_valid += 1
        details.append({
            "request_id": item.request_id,
            "context_id": item.context_id,
            "best_action": item.label.best_action,
            "optimal_actions": list(item.label.optimal_actions),
            "selected_action": score.predicted_action,
            "valid": valid,
            "fallback": bool(parsed.get("fallback", False)),
            "invalid": bool(score.invalid),
            "optimal": bool(score.optimal),
            "regret": float(score.regret),
            "over_probe": bool(score.over_probe),
            "under_probe": bool(score.under_probe),
            "probe_target_correct": score.probe_target_correct,
            "input_tokens": parsed.get("input_tokens"),
            "output_tokens": parsed.get("output_tokens"),
            "latency_ms": parsed.get("latency_ms"),
            "gpu_time_s": parsed.get("gpu_time_s"),
        })
    valid_regrets = [float(score.regret) for score in valid_scores]
    all_regrets = [float(score.regret) for score in scores]
    probe_scores = [score for score in valid_scores if score.probe_target_correct is not None]
    distinct_actions = sorted({score.predicted_action for score in valid_scores})
    class_rows = _action_class_rows(details)
    baselines = dict(baselines or baseline_diagnostics(plan))
    always_commit_regret = float(baselines["always_commit"]["mean_regret"])
    info_regret = float(baselines["information_gain"]["mean_regret"])
    mean_regret_valid = (sum(valid_regrets) / len(valid_regrets)) if valid_regrets else None
    mean_regret_all = sum(all_regrets) / len(all_regrets)
    correct_commit = sum(row["selected_action"] == "COMMIT" and row["optimal"] for row in details if row["valid"])
    correct_probes = sum(row["selected_action"].startswith("PROBE") and row["optimal"] for row in details if row["valid"])
    action_counts = {action: sum(row["selected_action"] == action for row in details) for action in ACTIONS}
    valid_action_counts = {action: sum(row["selected_action"] == action and row["valid"] for row in details) for action in ACTIONS}
    criteria = {
        "valid_at_least_11": valid_count >= 11,
        "optimal_at_least_8": optimal_valid >= 8,
        "at_least_one_correct_each_optimal_class": all(class_rows[action]["correct"] >= 1 for action in ACTIONS),
        "non_constant": len(distinct_actions) >= 2,
        "mean_regret_below_always_commit": mean_regret_valid is not None and mean_regret_valid < always_commit_regret,
    }
    eligible = all(criteria.values())
    return {
        "arm": arm,
        "model_key": ARM_MODEL[arm],
        "n": len(specs),
        "complete": True,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "invalid_or_fallback_count": invalid_count,
        "fallback_count": fallback_count,
        "valid_action_rate": valid_count / len(specs),
        "optimal_count": optimal_valid,
        "optimal_action_accuracy_valid": (optimal_valid / valid_count) if valid_count else None,
        "optimal_action_accuracy_all": optimal_valid / len(specs),
        "per_action_class_accuracy": class_rows,
        "mean_regret_valid": mean_regret_valid,
        "mean_regret_all": mean_regret_all,
        "max_regret": max(all_regrets),
        "action_counts": action_counts,
        "valid_action_counts": valid_action_counts,
        "action_distribution": {action: count / len(specs) for action, count in action_counts.items()},
        "distinct_valid_actions": distinct_actions,
        "correct_commit_count": correct_commit,
        "correct_probe_count": correct_probes,
        "over_probe_rate_valid": (sum(score.over_probe for score in valid_scores) / valid_count) if valid_count else None,
        "under_probe_rate_valid": (sum(score.under_probe for score in valid_scores) / valid_count) if valid_count else None,
        "tool_selection_accuracy_valid": (sum(bool(score.probe_target_correct) for score in probe_scores) / len(probe_scores)) if probe_scores else None,
        "tool_selection_accuracy_note": ("undefined: no valid probe action had a probe_target_correct value" if not probe_scores else None),
        "gap_to_information_gain": {
            "accuracy_delta_all": (optimal_valid / len(specs)) - float(baselines["information_gain"]["optimal_action_accuracy"]),
            "mean_regret_delta_all": mean_regret_all - info_regret,
        },
        "comparison_to_always_commit": {
            "accuracy_delta_all": (optimal_valid / len(specs)) - float(baselines["always_commit"]["optimal_action_accuracy"]),
            "mean_regret_delta_all": mean_regret_all - always_commit_regret,
        },
        "eligibility": criteria,
        "eligible_for_capacity_followup": eligible,
        "eligibility_note": None if eligible else "one or more development criteria failed",
        "details": details,
    }


def paired_comparison(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    plan: NF4Plan,
    left_arm: str,
    right_arm: str,
) -> dict[str, Any]:
    left = score_arm(left_rows, plan, left_arm)
    right = score_arm(right_rows, plan, right_arm)
    left_by_id = {row["context_id"]: row for row in left["details"]}
    right_by_id = {row["context_id"]: row for row in right["details"]}
    pairs = []
    for context_id in vlm_smoke.BASE_IDS:
        lrow = left_by_id[context_id]
        rrow = right_by_id[context_id]
        pairs.append({
            "context_id": context_id,
            "left_action": lrow["selected_action"],
            "right_action": rrow["selected_action"],
            "left_optimal": bool(lrow["optimal"]),
            "right_optimal": bool(rrow["optimal"]),
            "optimal_delta": int(bool(rrow["optimal"])) - int(bool(lrow["optimal"])),
            "regret_delta": float(rrow["regret"]) - float(lrow["regret"]),
            "action_changed": lrow["selected_action"] != rrow["selected_action"],
        })
    return {
        "left_arm": left_arm,
        "right_arm": right_arm,
        "left_model": left["model_key"],
        "right_model": right["model_key"],
        "n_pairs": len(pairs),
        "accuracy_delta_right_minus_left": (right["optimal_count"] - left["optimal_count"]) / len(pairs),
        "mean_regret_delta_right_minus_left": (sum(pair["regret_delta"] for pair in pairs) / len(pairs)),
        "pairs": pairs,
        "confirmatory_p_value": None,
        "interpretation": "descriptive paired development comparison only",
    }


def historical_comparator_scores(
    plan: NF4Plan,
    historical_records: Sequence[Mapping[str, Any]],
    historical_arm: str,
    new_arm: str,
) -> dict[str, Any]:
    historical_by_id = {row["request_id"]: row for row in historical_records}
    rows: list[dict[str, Any]] = []
    for item in plan.arm_requests(new_arm):
        # Request ids are Q1-01..Q1-12; context ids are descriptive and do not
        # end in the two-digit index, so derive the historical key from the id.
        number = item.request_id.rsplit("-", 1)[-1]
        source_id = f"{historical_arm}-{number}"
        parsed = historical_by_id.get(source_id)
        if parsed is None:
            continue
        rows.append({
            "request_id": item.request_id,
            "context_id": item.context_id,
            "selected_action": parsed["selected_action"],
            "valid": bool(parsed.get("valid", False)),
            "fallback": bool(parsed.get("fallback", False)),
        })
    if len(rows) != 12:
        raise ValueError(f"historical comparator {historical_arm}: expected 12 matched rows, got {len(rows)}")
    return {
        "historical_arm": historical_arm,
        "new_arm": new_arm,
        "summary": score_arm(rows, plan, new_arm),
        "confounds": ["quantization", "compute_precision", "runtime"],
        "interpretation": "secondary descriptive comparison; not an isolated quantization effect",
    }


def action_class_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return _action_class_rows(rows)


def build_checkpoint_manifest(model_key: str, snapshot: Path, *, hash_files: bool = True) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    snapshot = Path(snapshot)
    files = []
    total_bytes = 0
    for name in spec["checkpoint_files"]:
        path = snapshot / name
        if not path.is_file():
            raise FileNotFoundError(f"missing checkpoint file: {path}")
        size = int(path.stat().st_size)
        digest = file_sha256(path) if hash_files else None
        total_bytes += size
        files.append({"path": name, "sha256": digest, "size_bytes": size})
    if total_bytes != spec["total_bytes"]:
        raise ValueError(f"{model_key}: total checkpoint bytes {total_bytes} != {spec['total_bytes']}")
    aggregate = sha256_json(files)
    if aggregate != spec["aggregate_sha256"]:
        raise ValueError(f"{model_key}: aggregate checkpoint hash mismatch: {aggregate}")
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if spec["model_type"] not in config.get("model_type", ""):
        raise ValueError(f"{model_key}: model_type mismatch")
    if spec["architecture"] not in config.get("architectures", []):
        raise ValueError(f"{model_key}: architecture mismatch")
    return {
        "model_id": spec["model_id"],
        "revision": spec["revision"],
        "model_type": config["model_type"],
        "config_architectures": config["architectures"],
        "snapshot_path": None,
        "snapshot_revision": spec["revision"],
        "snapshot_env": f"RULESHIFT_{model_key.upper()}_SNAPSHOT_PATH",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "aggregate_sha256": aggregate,
        "files": files,
        "verified_at_prepare": True,
    }


def verify_checkpoint_manifest(manifest: Mapping[str, Any], *, hash_files: bool = True) -> None:
    model_key = str(manifest.get("model_key", ""))
    if model_key not in MODEL_SPECS:
        for key, spec in MODEL_SPECS.items():
            if manifest.get("model_id") == spec["model_id"] and manifest.get("revision") == spec["revision"]:
                model_key = key
                break
    if model_key not in MODEL_SPECS:
        raise ValueError("checkpoint manifest does not identify a known model")
    spec = MODEL_SPECS[model_key]
    snapshot_value = os.environ.get(str(manifest.get("snapshot_env", "")))
    if not snapshot_value and manifest.get("snapshot_path"):
        snapshot_value = str(manifest["snapshot_path"])
    if not snapshot_value:
        raise ValueError("checkpoint snapshot path environment variable is not set")
    snapshot = Path(snapshot_value)
    files = manifest.get("files", [])
    if [item["path"] for item in files] != list(spec["checkpoint_files"]):
        raise ValueError(f"{model_key}: checkpoint file order/set mismatch")
    actual = sorted(path.name for path in snapshot.iterdir() if path.is_file())
    if actual != sorted(spec["checkpoint_files"]):
        raise ValueError(f"{model_key}: checkpoint snapshot file set changed: {actual}")
    total_bytes = 0
    for item in files:
        path = snapshot / item["path"]
        size = int(path.stat().st_size)
        if size != item["size_bytes"]:
            raise ValueError(f"{model_key}: checkpoint size mismatch: {item['path']}")
        total_bytes += size
        if hash_files and file_sha256(path) != item["sha256"]:
            raise ValueError(f"{model_key}: checkpoint hash mismatch: {item['path']}")
    if total_bytes != manifest["total_bytes"]:
        raise ValueError(f"{model_key}: checkpoint total bytes mismatch")


def freeze_artifacts(out_dir: Path, plan: NF4Plan, checkpoint_manifests: Mapping[str, Any], *, protocol: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "prompt_manifest.json", prompt_manifest(plan))
    write_jsonl(out_dir / "prompts.jsonl", [
        {"global_index": item.global_index, "model_key": item.model_key, "request_index": item.request_index, "request_id": item.request_id, "phase": item.phase, "arm": item.arm, "context_id": item.context_id, "prompt_sha256": sha256_text(item.prompt), "prompt": item.prompt}
        for item in plan.requests
    ])
    write_jsonl(out_dir / "public_payloads.jsonl", [
        {"request_id": item.request_id, "model_key": item.model_key, "public_payload_sha256": sha256_json(dict(item.public_payload)), "public_payload": dict(item.public_payload)}
        for item in plan.requests
    ])
    write_json(out_dir / "request_manifest.json", [manifest_record(item) for item in plan.requests])
    write_json(out_dir / "reference_labels.json", reference_payload(plan))
    write_json(out_dir / "analysis_plan.json", analysis_plan_payload())
    write_json(out_dir / "runtime_contract.json", runtime_contract())
    write_json(out_dir / "dependency_lock.json", dependency_payload())
    write_json(out_dir / "checkpoint_manifest_3b.json", dict(checkpoint_manifests["3b"]))
    write_json(out_dir / "checkpoint_manifest_7b.json", dict(checkpoint_manifests["7b"]))
    write_json(out_dir / "controls.json", {
        "fixtures": [
            {"request_id": item.request_id, "model_key": item.model_key, "control_action": item.control_action, "context_id": item.context_id, "prompt": item.prompt}
            for item in plan.requests if item.phase == "positive_control"
        ],
        "synthetic": True,
        "enters_benchmark_accuracy": False,
    })
    artifact_names = (
        "prompt_manifest.json", "prompts.jsonl", "public_payloads.jsonl",
        "request_manifest.json", "reference_labels.json", "analysis_plan.json",
        "runtime_contract.json", "dependency_lock.json",
        "checkpoint_manifest_3b.json", "checkpoint_manifest_7b.json", "controls.json",
        "preservation_ledger.json",
    )
    artifacts = {name: file_sha256(out_dir / name) for name in artifact_names}
    source = {path.relative_to(repo_root()).as_posix(): file_sha256(path) for path in source_paths(protocol)}
    freeze = {
        "freeze_version": "vlm-nf4-capacity-freeze-v1",
        "experiment_id": EXPERIMENT_ID,
        "protocol_sha256": file_sha256(Path(protocol)),
        "source_sha256": source,
        "artifacts": artifacts,
        "checkpoint_aggregates": {key: str(checkpoint_manifests[key]["aggregate_sha256"]) for key in MODEL_KEYS},
        "request_cap": TOTAL_REQUEST_CAP,
        "per_model_request_cap": PER_MODEL_REQUEST_CAP,
        "quantization": quantization_payload(),
        "dependencies": dependency_payload(),
    }
    write_json(out_dir / "freeze.json", freeze)
    (out_dir / "freeze.sha256").write_text(file_sha256(out_dir / "freeze.json") + "\n", encoding="utf-8")
    return freeze


def verify_freeze(frozen: Path, *, source_paths_: Sequence[Path] | None = None) -> dict[str, Any]:
    frozen = Path(frozen)
    freeze = json.loads((frozen / "freeze.json").read_text(encoding="utf-8"))
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("freeze experiment id mismatch")
    if (frozen / "freeze.sha256").read_text(encoding="utf-8").strip() != file_sha256(frozen / "freeze.json"):
        raise ValueError("freeze.sha256 mismatch")
    expected_sources = dict(freeze["source_sha256"])
    paths = list(source_paths_) if source_paths_ is not None else source_paths(Path("docs/VLM_NF4_CAPACITY_PROTOCOL.md"))
    for path in paths:
        rel = Path(path).resolve().relative_to(repo_root()).as_posix()
        if rel not in expected_sources:
            raise ValueError(f"source path not in freeze: {rel}")
        if file_sha256(path) != expected_sources[rel]:
            raise ValueError(f"source hash mismatch: {rel}")
    if len(expected_sources) != len(paths):
        raise ValueError("freeze source set size mismatch")
    for name, digest in freeze["artifacts"].items():
        if file_sha256(frozen / name) != digest:
            raise ValueError(f"artifact hash mismatch: {name}")
    return freeze

