"""CPU tests for the P2 representation-controlled packet."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from ruleshift.evaluator.blink_representation_controlled import (
    TOTAL_SAMPLES,
    baseline_report,
    emit_object_detection_pp,
    emit_semantic_pp,
    load_source_rows,
    parse_choice,
    preflight_packet,
    prior_exclusions,
    score_predictions,
    select_samples,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "blink" / "raw"
PRIOR = ROOT / "results" / "blink_qwen7b_nf4_rebaseline_v1" / "request_manifest.json"
PACKET = ROOT / "results" / "blink_representation_controlled_v1"
OFFICIAL = ROOT / "data" / "external" / "perception_programs_repo" / "generate_perception_program.py"


def test_selection_is_fresh_balanced_and_cluster_unique():
    if not RAW.exists() or not PRIOR.exists():
        pytest.skip("local frozen BLINK sources are not present")
    rows = load_source_rows(RAW)
    ids, hashes = prior_exclusions(PRIOR)
    selected, audit = select_samples(rows, ids, hashes)
    assert len(selected) == TOTAL_SAMPLES
    assert Counter(row.task for row in selected) == {"Object_Localization": 24, "Semantic_Correspondence": 24}
    assert Counter(row.answer for row in selected) == {"(A)": 18, "(B)": 18, "(C)": 6, "(D)": 6}
    assert audit["selected_cluster_count"] == TOTAL_SAMPLES
    assert not ({row.idx for row in selected} & ids)
    assert not any(set(row.image_hashes) & hashes for row in selected)


def test_parse_choice_uses_official_last_label_and_strict_flag():
    assert parse_choice("(A)", ["(A)", "(B)"])["valid"] is True
    assert parse_choice("(B)", ["(A)", "(B)"])["valid"] is True
    assert parse_choice("Answer: (B)", ["(A)", "(B)"])["valid"] is True
    assert parse_choice("Answer: (B)", ["(A)", "(B)"])["strict_format"] is False
    assert parse_choice("", ["(A)", "(B)"])["label"] is None
    assert parse_choice("(C)", ["(A)", "(B)"])["valid"] is False


def test_baselines_are_label_free_and_tool_only_is_pending():
    if not RAW.exists() or not PRIOR.exists():
        pytest.skip("local frozen BLINK sources are not present")
    rows = load_source_rows(RAW)
    ids, hashes = prior_exclusions(PRIOR)
    selected, _audit = select_samples(rows, ids, hashes)
    candidates = [
        row
        for task in rows
        for row in rows[task]
        if row.idx not in ids and not (set(row.image_hashes) & hashes)
    ]
    report = baseline_report(selected, candidates)
    assert report["overall"]["uniform_random_expected_accuracy"] == 0.375
    assert report["overall"]["task_prior_accuracy"] == 0.375
    assert report["tasks"]["Object_Localization"]["task_prior_label"] == "(B)"
    assert report["tasks"]["Semantic_Correspondence"]["task_prior_label"] == "(A)"
    assert report["tasks"]["Object_Localization"]["tool_only_status"] == "PENDING_TOOL_STAGE"
    sc_row = next(row for row in selected if row.task == "Semantic_Correspondence")
    partial = baseline_report(
        selected,
        candidates,
        {
            sc_row.idx: {
                "candidates": [
                    {"id": "A", "score": 0.1},
                    {"id": "B", "score": 0.2},
                    {"id": "C", "score": 0.3},
                    {"id": "D", "score": 0.4},
                ]
            }
        },
    )
    assert partial["tasks"]["Semantic_Correspondence"]["tool_only_status"] == "PARTIAL"
    assert partial["tasks"]["Semantic_Correspondence"]["tool_only_covered"] == 1

def test_emitters_are_byte_identical_to_official_when_available():
    if not OFFICIAL.exists():
        pytest.skip("official P2 checkout is not present")
    spec = importlib.util.spec_from_file_location("official_pp", OFFICIAL)
    official = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(official)
    detections = [
        {"label": "cat", "confidence": 0.91234, "bbox": [10, 20, 300, 400]},
        {"label": "dog", "confidence": 1.0, "bbox": [0, 0, 1000, 1000]},
    ]
    ours_text, ours_json = emit_object_detection_pp(detections)
    off_text, off_json = official.emit_perception_program("object-detection", detections)
    assert ours_text == off_text
    assert ours_json == off_json
    scores = {"(A)": 0.1, "(B)": 0.9876543, "(C)": 0.3, "(D)": 0.42}
    coords = [1, 2, 3, 4, 5, 6, 7, 8]
    ours_text, ours_json = emit_semantic_pp(scores, coords)
    off_text, off_json = official.emit_perception_program("semantic", {"scores": scores, "tgt_coords": coords})
    assert ours_text == off_text
    assert ours_json == off_json


def test_packet_preflight_and_synthetic_pairing():
    if not PACKET.exists():
        pytest.skip("local CPU packet is not present")
    report = preflight_packet(PACKET)
    assert report["ok"] is True, report["checks"]
    payloads = [json.loads(line) for line in (PACKET / "synthetic" / "request_payloads.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    references = json.loads((PACKET / "reference_manifest.json").read_text(encoding="utf-8"))["samples"]
    responses = [json.loads(line) for line in (PACKET / "synthetic" / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(payloads) == 192
    assert len(responses) == 192
    scores = score_predictions(payloads, responses, references, bootstrap_iterations=200)
    assert scores["primary_R2_vs_R3"]["paired_samples"] == 48
    assert scores["conditions"]["R0"]["n"] == 48
    by_id = {row["request_id"]: row for row in payloads}
    for payload in payloads:
        if payload["condition"] != "R2":
            continue
        partner = by_id[payload["request_id"].replace("-r2", "-r3")]
        assert payload["tool_record_sha256"] == partner["tool_record_sha256"]
        assert payload["perception_program_sha256"] is None
        assert partner["perception_program_sha256"] is not None