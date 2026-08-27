"""Per-node cost instrumentation (offline)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from quickstart import EchoLLM, InMemoryRetriever  # noqa: E402

from ragloop import Deps, Document, RagLoop  # noqa: E402
from ragloop.engine.trace import Tracer, estimate_usd  # noqa: E402


def test_ask_returns_per_node_trace():
    r = InMemoryRetriever()
    r.add([Document("policy:0", "Customers may request a refund within 30 days of purchase.")])
    result = RagLoop(Deps(retriever=r, llm=EchoLLM(), k=3), max_attempts=2).ask(
        "What is the refund window?"
    )
    trace = result["trace"]
    assert "plan" in trace["nodes"]
    assert "retrieve" in trace["nodes"]
    assert "generate" in trace["nodes"]
    assert trace["nodes"]["plan"]["llm_calls"] >= 1
    assert trace["nodes"]["generate"]["llm_calls"] >= 1
    assert trace["retrieval_count"] >= 1
    assert trace["total_tokens"] >= 1
    assert trace["total_latency_s"] >= 0


def test_tracer_attributes_llm_to_current_span():
    t = Tracer()
    with t.span("plan"):
        t.record_llm(100, 20)
    with t.span("generate"):
        t.record_llm(40, 10)
    snap = t.snapshot()
    assert snap["nodes"]["plan"]["tokens"] == 30  # 120 // 4
    assert snap["nodes"]["generate"]["tokens"] == 12
    assert snap["total_llm_calls"] == 2


def test_estimate_usd_known_model():
    cost = estimate_usd(4_000_000, 4_000_000, "claude-sonnet-4-6")
    assert cost is not None and cost > 0
    assert estimate_usd(100, 100, "echo-llm") is None
