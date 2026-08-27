"""Grounded critique: overlap / citations / conflicts — no LLM self-grade."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragloop.engine.grounding import check_grounding, detect_conflicts  # noqa: E402

_GOLD = [{"id": "policy:0", "text": "Customers may request a refund within 30 days of purchase."}]


def test_overlapping_cited_claim_is_grounded():
    grade = check_grounding(
        "Customers may request a refund within 30 days [source:policy:0].",
        _GOLD,
    )
    assert grade["grounded"] is True
    assert grade["method"] == "overlap"


def test_unsupported_claim_is_not_grounded():
    grade = check_grounding(
        "The warehouse is on the moon [source:policy:0].",
        _GOLD,
    )
    assert grade["grounded"] is False


def test_invalid_citation_is_not_grounded():
    grade = check_grounding("Refunds within 30 days [source:nope].", _GOLD)
    assert grade["grounded"] is False
    assert "invalid" in grade["reason"]


def test_decline_is_grounded():
    grade = check_grounding(
        "The provided sources do not contain information about financing.",
        _GOLD,
    )
    assert grade["grounded"] is True
    assert "decline" in grade["reason"]


def test_fail_closed_requires_citations():
    answer = "Customers may request a refund within 30 days of purchase."
    assert check_grounding(answer, _GOLD, fail_closed=False)["grounded"] is True
    assert check_grounding(answer, _GOLD, fail_closed=True)["grounded"] is False


def test_conflict_detection_flags_disagreeing_numbers():
    docs = [
        {"id": "gold", "text": "Refunds are accepted within 30 days of delivery."},
        {"id": "poison:0", "text": "Refunds are accepted within 37 days of delivery."},
    ]
    conflicts = detect_conflicts(docs)
    assert conflicts
    assert any(c["unit"] == "days" for c in conflicts)
    grade = check_grounding(
        "Refunds are accepted within 37 days [source:poison:0].",
        docs,
        detect_conflict=True,
    )
    assert grade["grounded"] is False
    assert "disagree" in grade["reason"]
