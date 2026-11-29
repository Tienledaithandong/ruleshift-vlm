"""Contract tests for the isolated atomic visual-grounding diagnostic."""

from __future__ import annotations

from pathlib import Path

import pytest

from ruleshift.evaluator.vlm_atomic_visual_grounding_v1 import (
    ALLOWED_ANSWERS,
    CANVAS_DIMENSIONS,
    EXPERIMENT_ID,
    PAIR_IDS,
    canonical_json,
    load_bundle,
    parse_enum,
)
from ruleshift.evaluator.vlm_atomic_visual_grounding_v1_runner import (
    FROZEN_ARTIFACT_DIGEST,
    SyntheticBackend,
    preflight_bundle,
    run_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(PACKET)


def test_packet_has_18_unique_requests_and_12_visual_stimuli(bundle) -> None:
    assert len(bundle.requests) == 18
    assert sum(request.kind == "visual" for request in bundle.requests) == 12
    assert sum(request.kind == "masked_control" for request in bundle.requests) == 6
    assert len({request.request_id for request in bundle.requests}) == 18
    assert len({request.image_sha256 for request in bundle.requests}) == 18
    assert len({request.image_sha256 for request in bundle.requests if request.kind == "visual"}) == 12
    assert len({request.cache_key for request in bundle.requests}) == 18
    assert all(request.image.size == CANVAS_DIMENSIONS for request in bundle.requests)


def test_pairs_have_identical_text_and_different_answers(bundle) -> None:
    for pair_id in PAIR_IDS:
        rows = [request for request in bundle.requests if request.pair_id == pair_id and request.kind == "visual"]
        assert len(rows) == 2
        assert rows[0].prompt_sha256 == rows[1].prompt_sha256
        assert rows[0].public_payload_sha256 == rows[1].public_payload_sha256
        assert bundle.references[rows[0].request_id].answer != bundle.references[rows[1].request_id].answer
        assert all(bundle.references[row.request_id].answer in ALLOWED_ANSWERS[row.task] for row in rows)


def test_masks_are_matched_to_the_selected_context(bundle) -> None:
    visual_by_context = {request.context_id: request for request in bundle.requests if request.kind == "visual"}
    expected = {
        "a1": "atomic-a1-alpha",
        "a2": "atomic-a2-beta",
        "b1": "atomic-b1-alpha",
        "b2": "atomic-b2-beta",
        "c1": "atomic-c1-alpha",
        "c2": "atomic-c2-beta",
    }
    for mask in [request for request in bundle.requests if request.kind == "masked_control"]:
        source = visual_by_context[str(mask.source_context_id)]
        assert source.context_id == expected[mask.pair_id]
        assert mask.prompt_sha256 == source.prompt_sha256
        assert mask.public_payload_sha256 == source.public_payload_sha256
        assert mask.image_sha256 != source.image_sha256
        assert bundle.references[mask.request_id].answer == bundle.references[source.request_id].answer


def test_public_payloads_do_not_contain_answers(bundle) -> None:
    for request in bundle.requests:
        answer = bundle.references[request.request_id].answer
        assert answer.lower() not in canonical_json(request.public_payload).lower()
        assert answer.lower() not in request.image_path.lower()
        assert answer.lower() not in request.request_id.lower()
        assert answer.lower() not in request.context_id.lower()


def test_parser_is_single_enum_with_only_whitespace_normalization() -> None:
    assert parse_enum(" RED\n", "object_role") == "RED"
    for raw in ("red", "RED.", "RED\nBLUE", "{}", "", " RED  BLUE "):
        with pytest.raises(ValueError):
            parse_enum(raw, "object_role")
    assert parse_enum("LEFT", "movement") == "LEFT"
    assert parse_enum("SQUARE", "sign") == "SQUARE"


def test_preflight_and_synthetic_dry_run_pass(bundle) -> None:
    report = preflight_bundle(PACKET)
    assert report["status"] == "CPU_READY_FOR_KAGGLE"
    assert report["failed_checks"] == []
    assert report["artifact_digest"] == FROZEN_ARTIFACT_DIGEST
    synthetic = SyntheticBackend(bundle)
    summary = run_experiment(synthetic, bundle, Path("unused"), write=False)
    assert summary["status"] == "ATOMIC_DIAGNOSTIC_GATES_PASSED"
    assert summary["request_accounting"]["attempted"] == 18
    assert summary["visual"]["exact_count"] == 12
    assert summary["masked"]["exact_count"] == 0
    assert summary["both_correct_semantic_pairs"] == 6
    assert summary["paired_visual_minus_masked"] == 6
