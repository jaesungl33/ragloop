"""Retrieval-confidence scoring (offline, no LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragloop.engine.confidence import retrieval_confidence  # noqa: E402


def test_empty_docs_are_zero():
    assert retrieval_confidence("refund window", []) == 0.0


def test_in_corpus_short_query_is_high():
    docs = [{"id": "p", "text": "You may request a refund within 30 days.", "score": 0.9}]
    conf = retrieval_confidence("What is the refund window?", docs)
    assert conf >= 0.5


def test_out_of_corpus_query_is_low():
    docs = [{"id": "p", "text": "You may request a refund within 30 days.", "score": 0.1}]
    conf = retrieval_confidence("Do you offer financing or payment plans?", docs)
    assert conf < 0.5
