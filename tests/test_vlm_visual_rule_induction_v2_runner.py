from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ruleshift.agents.vlm_backend import ModelResponse
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    build_bundle,
    canonical_json,
)
from ruleshift.evaluator.vlm_visual_rule_induction_v2_runner import (
    FROZEN_ARTIFACT_DIGEST,
    build_model_request,
    evaluate_output,
    execute,
    ordered_requests,
    preflight,
)


class OracleBackend:
    backend_id = "SYNTHETIC_TEST_ORACLE"

    def __init__(self, bundle, fail_call: int | None = None) -> None:
        contexts = {context.context_id: context for context in bundle.all_contexts}
        self.responses = {}
        for request in bundle.requests:
            context = contexts[request.context_id]
            self.responses[(request.prompt, request.image_sha256)] = canonical_json(
                context.oracle_prediction().as_payload()
            )
        self.fail_call = fail_call
        self.calls = 0
        self.last_metadata = {}

    def generate(self, request):
        self.calls += 1
        text = "{}" if self.fail_call == self.calls else self.responses[(request.prompt, request.image_hash)]
        self.last_metadata = {
            "image_seen": True,
            "vision_tensor_shape": [1, 3, 2, 2],
            "gpu_time_s": 0.0,
            "cuda_peak_allocated_bytes": 0,
            "cuda_peak_reserved_bytes": 0,
            "synthetic_stub": True,
        }
        return ModelResponse(
            text=text,
            input_tokens=10,
            output_tokens=20,
            latency_ms=1.0,
            model_id=request.model_id,
            backend_id=self.backend_id,
        )


@pytest.fixture(scope="module")
def bundle():
    return build_bundle()


def test_preflight_keeps_frozen_36_request_order(bundle):
    audit = preflight(bundle)
    assert audit["passed"] is True
    assert audit["request_count"] == 36
    assert [item["name"] for item in audit["checks"] if not item["passed"]] == []
    ordered = ordered_requests(bundle)
    assert [request.request_id for request in ordered[:6]] == [f"vlm-v2-cp-0{i}" for i in range(1, 7)]
    assert ordered[6].request_id == "vlm-v2-q-001"
    assert ordered[-1].request_id == "vlm-v2-cn-06"


def test_artifact_digest_is_the_frozen_value(bundle):
    from ruleshift.evaluator.vlm_visual_rule_induction_v2 import artifact_digest
    assert artifact_digest(bundle) == FROZEN_ARTIFACT_DIGEST


def test_model_request_carries_the_real_rgb_frame(bundle):
    request = ordered_requests(bundle)[0]
    model_request = build_model_request(request)
    assert model_request.input_mode == "rgb"
    assert tuple(model_request.image.shape) == (1400, 1000, 3)
    assert model_request.image_hash == request.image_sha256
    assert "sha256:" in model_request.fingerprint()
    assert request.cache_key in {item.cache_key for item in bundle.requests}


def test_invalid_output_is_not_repaired(bundle):
    context = {item.context_id: item for item in bundle.all_contexts}["v2-pair-01-a"]
    evaluation = evaluate_output(context, "{}")
    assert evaluation["parsed_valid"] is False
    assert evaluation["selector"]["selected_action"] is None
    assert evaluation["fallback_used"] is False
    assert evaluation["regret"] == evaluation["reference"]["best_value"] - evaluation["reference"]["worst_feasible_value"]


def test_synthetic_full_run_is_labelled_and_checksummed(bundle, tmp_path):
    out = tmp_path / "run"
    summary = execute(bundle, OracleBackend(bundle), out, mode="synthetic")
    assert summary["status"] == "COMPLETE"
    assert summary["requests_attempted"] == 36
    assert summary["requests_remaining"] == 0
    assert summary["synthetic_only"] is True
    assert summary["model_loaded"] is False
    assert summary["base"]["valid_structured_outputs"] == 24
    assert summary["positive_controls"]["passed"] is True
    assert summary["nuisance_controls"]["passed"] is True
    assert summary["all_preregistered_gates_passed"] is True
    assert len((out / "raw" / "requests.jsonl").read_text(encoding="utf-8").splitlines()) == 36
    assert len((out / "raw" / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 36
    assert len((out / "evaluations.jsonl").read_text(encoding="utf-8").splitlines()) == 36
    assert len(list((out / "images").glob("*.png"))) == 36
    for line in (out / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == digest
    first_request = json.loads((out / "raw" / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "reference" not in first_request
    assert "rule_id" not in json.dumps(first_request["public_payload"])


def test_positive_gate_stops_before_base(bundle, tmp_path):
    out = tmp_path / "gate"
    summary = execute(bundle, OracleBackend(bundle, fail_call=4), out, mode="synthetic")
    assert summary["status"] == "POSITIVE_CONTROL_GATE_FAILED"
    assert summary["requests_attempted"] == 6
    assert summary["base"]["count"] == 0
    assert summary["positive_controls"]["passed"] is False
    assert not (out / "evaluations.jsonl").read_text(encoding="utf-8").splitlines()[6:]


def test_synthetic_positive_control_semantics(bundle, tmp_path):
    out = tmp_path / "positive"
    summary = execute(bundle, OracleBackend(bundle), out, mode="synthetic")
    rows = summary["positive_controls"]["rows"]
    assert [row["action"] for row in rows] == ["PROBE_SIGN", "PROBE_BLUE", "PROBE_SIGN", "PROBE_BLUE", "PROBE_SIGN", "PROBE_BLUE"]
    assert all(row["exact_table"] and row["exact_action"] for row in rows)
