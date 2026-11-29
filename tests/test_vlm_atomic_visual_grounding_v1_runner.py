"""Runner behavior tests: strict parsing, attempted-call accounting, no retries."""

from __future__ import annotations

from pathlib import Path

from ruleshift.agents.vlm_backend import ModelResponse
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import EXPERIMENT_ID, load_bundle
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1_runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


class FormatFailureBackend:
    backend_id = "STUB_FORMAT_FAILURE"
    model_id = "stub"
    revision = None

    def __init__(self) -> None:
        self.calls = 0
        self.last_metadata = {}

    def generate(self, request):
        self.calls += 1
        return ModelResponse(
            text="RED." if request.available_actions[0] == "RED" else "UP.",
            input_tokens=100,
            output_tokens=2,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )


class PartialExceptionBackend:
    backend_id = "STUB_PARTIAL_FAILURE"
    model_id = "stub"
    revision = None

    def __init__(self, bundle) -> None:
        self.calls = 0
        self.last_metadata = {}
        self._answers = {
            item.image_sha256: bundle.references[item.request_id].answer
            for item in bundle.requests
        }

    def generate(self, request):
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError("synthetic transport failure")
        return ModelResponse(
            text=self._answers[request.image_hash],
            input_tokens=100,
            output_tokens=1,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )


def test_every_call_is_attempted_and_format_failures_are_not_repaired() -> None:
    bundle = load_bundle(PACKET)
    backend = FormatFailureBackend()
    summary = run_experiment(backend, bundle, Path("unused"), write=False)
    assert backend.calls == 18
    assert summary["request_accounting"]["attempted"] == 18
    assert summary["request_accounting"]["remaining"] == 0
    assert summary["request_accounting"]["automatic_retries"] == 0
    assert summary["format_failures"] == 18
    assert summary["visual"]["exact_count"] == 0
    assert summary["status"] == "ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED"


def test_transport_failure_is_preserved_and_other_requests_still_run() -> None:
    bundle = load_bundle(PACKET)
    backend = PartialExceptionBackend(bundle)
    summary = run_experiment(backend, bundle, Path("unused"), write=False)
    assert backend.calls == 18
    assert summary["request_accounting"]["attempted"] == 18
    assert summary["request_accounting"]["automatic_retries"] == 0
    assert any(row["reason"] if "reason" in row else row["error"] for row in summary["raw_errors"])
    assert summary["visual"]["exact_count"] == 11
