"""Focused tests for the BLINK packet contract and multi-image adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruleshift.agents.vlm_backend import ModelRequest, build_chat_messages
from ruleshift.evaluator.blink_rebaseline import (
    EXPERIMENT_ID,
    choice_labels,
    load_bundle,
    make_model_request,
    parse_choice,
)

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "results" / EXPERIMENT_ID


def test_choice_labels() -> None:
    assert choice_labels(2) == ("(A)", "(B)")
    assert choice_labels(4) == ("(A)", "(B)", "(C)", "(D)")


def test_parse_choice_is_strict_but_strips_whitespace() -> None:
    assert parse_choice(" (A)\n", ("(A)", "(B)")) == "(A)"
    with pytest.raises(ValueError):
        parse_choice("A", ("(A)", "(B)"))
    with pytest.raises(ValueError):
        parse_choice("(A) because it is visible", ("(A)", "(B)"))


def test_multi_image_message_keeps_one_text_and_each_image() -> None:
    image_a = np.zeros((4, 5, 3), dtype=np.uint8)
    image_b = np.ones((6, 7, 3), dtype=np.uint8)
    request = ModelRequest(
        model_id="test",
        prompt="Which point corresponds?",
        image_hash="sha256:test",
        history_hash="none",
        available_actions=("Point A", "Point B"),
        candidate_hash="sha256:candidate",
        decoding_seed=0,
        input_mode="rgb",
        images=(image_a, image_b),
    )
    content = build_chat_messages(request)[0]["content"]
    assert content[0] == {"type": "text", "text": "Which point corresponds?"}
    assert [item["type"] for item in content[1:]] == ["image", "image"]
    assert content[1]["image"].shape == (4, 5, 3)
    assert content[2]["image"].shape == (6, 7, 3)


def test_image_and_images_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError):
        ModelRequest(
            model_id="test",
            prompt="p",
            image_hash="h",
            history_hash="h",
            available_actions=("(A)",),
            candidate_hash="c",
            decoding_seed=0,
            input_mode="rgb",
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            images=(np.zeros((2, 2, 3), dtype=np.uint8),),
        )


@pytest.mark.skipif(not (PACKET / "public_manifest.json").is_file(), reason="frozen local packet unavailable")
def test_semantic_sample_builds_two_image_request() -> None:
    bundle = load_bundle(PACKET)
    request = next(
        item for item in bundle["requests"]
        if item["task"] == "Semantic_Correspondence" and item["condition"] == "visual"
    )
    model_request = make_model_request(bundle, request)
    assert model_request.input_mode == "rgb"
    assert model_request.image is None
    assert model_request.images is not None and len(model_request.images) == 2
    assert model_request.prompt == request["prompt"]
    text_request = next(
        item for item in bundle["requests"]
        if item["sample_id"] == request["sample_id"] and item["condition"] == "text_only"
    )
    model_text = make_model_request(bundle, text_request)
    assert model_text.input_mode == "text"
    assert model_text.image is None and model_text.images is None
    assert model_text.prompt == model_request.prompt
