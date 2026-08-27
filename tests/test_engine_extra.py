"""Tests for the parts that the happy-path suite doesn't cover:
the self-correcting retry loop, JSON parser, fusion, gating, and routing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from quickstart import EchoLLM, InMemoryRetriever  # noqa: E402

from ragloop import Deps, Document, LLMProvider, RagLoop, Retriever  # noqa: E402
from ragloop.engine.nodes import (  # noqa: E402
    _parse_json,
    fuse,
    retrieve,
    route_after_critic,
    route_after_generate,
    score,
)


def _retriever():
    r = InMemoryRetriever()
    r.add([
        Document("policy:0", "Customers may request a refund within 30 days of purchase."),
        Document("policy:1", "Shipping is free on orders over $50."),
    ])
    return r


class _HallucinateThenGround(LLMProvider):
    """First generate is unsupported; second overlaps the gold chunk."""

    def __init__(self):
        self.gen_calls = 0

    def complete(self, system: str, prompt: str) -> str:
        if "decompose" in system:
            return '["refund policy"]'
        self.gen_calls += 1
        if self.gen_calls == 1:
            return "The warehouse is on the moon [source:policy:0]."
        return "Customers may request a refund within 30 days of purchase [source:policy:0]."


class _AlwaysHallucinate(LLMProvider):
    def complete(self, system: str, prompt: str) -> str:
        if "decompose" in system:
            return '["refund policy"]'
        return "The moon is made of cheese [source:policy:0]."


class _OverlapNoCite(LLMProvider):
    def complete(self, system: str, prompt: str) -> str:
        if "decompose" in system:
            return '["refund policy"]'
        return "Customers may request a refund within 30 days of purchase."


def test_retry_loop_recovers_then_stops():
    """Ungrounded on attempt 1 -> back-edge -> grounded on attempt 2."""
    llm = _HallucinateThenGround()
    loop = RagLoop(
        Deps(retriever=_retriever(), llm=llm, k=3, confidence_threshold=None),
        max_attempts=3,
    )
    result = loop.ask("What is the refund window?")
    assert result["attempts"] == 2
    assert result["grounded"] is True
    assert llm.gen_calls == 2
    assert result["critique_skipped"] is False


def test_retry_is_bounded_when_never_grounded():
    """Always-ungrounded must stop at max_attempts, not spin forever."""
    loop = RagLoop(
        Deps(retriever=_retriever(), llm=_AlwaysHallucinate(), k=3, confidence_threshold=None),
        max_attempts=2,
    )
    result = loop.ask("What is the refund window?")
    assert result["attempts"] == 2
    assert result["grounded"] is False


def test_fail_open_accepts_overlap_without_citations():
    loop = RagLoop(
        Deps(retriever=_retriever(), llm=_OverlapNoCite(), k=3, confidence_threshold=None),
        max_attempts=2,
    )
    assert loop.ask("refund?")["grounded"] is True


def test_fail_closed_rejects_missing_citations():
    deps = Deps(
        retriever=_retriever(),
        llm=_OverlapNoCite(),
        k=3,
        fail_closed=True,
        confidence_threshold=None,
    )
    result = RagLoop(deps, max_attempts=2).ask("refund?")
    assert result["grounded"] is False
    assert result["attempts"] == 2


def test_parse_json_tolerates_fences_and_prose():
    assert _parse_json('```json\n{"grounded": true}\n```', {}) == {"grounded": True}
    assert _parse_json('Sure! ["a", "b"] hope that helps', None) == ["a", "b"]
    assert _parse_json("not json at all", {"fallback": 1}) == {"fallback": 1}


def test_fuse_deduplicates_and_ranks_by_score():
    state = {"retrieved": [
        {"id": "a", "text": "same prefix text here", "score": 0.2},
        {"id": "b", "text": "same prefix text here", "score": 0.9},
        {"id": "c", "text": "a clearly different chunk", "score": 0.5},
    ]}

    class _D:
        k = 5

    out = fuse(state, _D())["retrieved"]
    ids = [d["id"] for d in out]
    assert "a" in ids or "b" in ids
    assert len([i for i in ids if i in {"a", "b"}]) == 1
    assert ids[0] == "b"


def test_retrieve_always_includes_original_query():
    """Regression: decomposition must not drop the raw-query search (recall safety)."""

    class _Recorder(Retriever):
        def __init__(self):
            self.searched = []

        def add(self, docs):
            pass

        def semantic_search(self, q, k=5):
            self.searched.append(q)
            return []

        def keyword_search(self, q, k=5):
            self.searched.append(q)
            return []

        def get_chunk(self, doc_id):
            return None

    rec = _Recorder()
    state = {"query": "What is the refund window?", "subtasks": ["refund policy", "returns"]}
    retrieve(state, Deps(retriever=rec, llm=None, k=3))  # type: ignore[arg-type]
    assert "What is the refund window?" in rec.searched
    assert "refund policy" in rec.searched


def test_route_after_critic():
    assert route_after_critic({"grade": {"grounded": True}, "attempts": 1, "max_attempts": 3}) == "done"
    assert route_after_critic({"grade": {"grounded": False}, "attempts": 1, "max_attempts": 3}) == "retry"
    assert route_after_critic({"grade": {"grounded": False}, "attempts": 3, "max_attempts": 3}) == "done"


def test_route_after_generate():
    assert route_after_generate({"skip_critique": True}) == "accept"
    assert route_after_generate({"skip_critique": False}) == "critique"
    assert route_after_generate({}) == "critique"


def test_high_confidence_skips_critique():
    loop = RagLoop(Deps(retriever=_retriever(), llm=EchoLLM(), k=3), max_attempts=2)
    result = loop.ask("What is the refund window?")
    assert result["critique_skipped"] is True
    assert result["grounded"] is True
    assert result["attempts"] == 1
    nodes = result["trace"]["nodes"]
    assert nodes.get("accept", {}).get("calls", 0) == 1
    assert nodes.get("critique", {}).get("calls", 0) == 0


def test_low_confidence_enters_critique():
    loop = RagLoop(
        Deps(retriever=_retriever(), llm=EchoLLM(), k=3, confidence_threshold=None),
        max_attempts=2,
    )
    result = loop.ask("What is the refund window?")
    assert result["critique_skipped"] is False
    nodes = result["trace"]["nodes"]
    assert nodes.get("critique", {}).get("calls", 0) >= 1
    assert nodes.get("accept", {}).get("calls", 0) == 0


def test_score_skip_respects_threshold():
    class _D:
        k = 5
        confidence_threshold = 0.5
        robustness_check = False

    high = {
        "query": "refund window",
        "retrieved": [{"id": "p", "text": "refund within 30 days", "score": 0.9}],
        "attempts": 0,
    }
    assert score(high, _D())["skip_critique"] is True
    low = {
        "query": "financing plans installment",
        "retrieved": [{"id": "p", "text": "refund within 30 days", "score": 0.1}],
        "attempts": 0,
    }
    assert score(low, _D())["skip_critique"] is False
