"""Per-node cost instrumentation for one ``RagLoop.ask`` call.

Wraps each graph node with a timer and attributes LLM tokens / retrieval
calls to the node that is currently running (via a contextvar). The result
is a breakdown a reviewer can actually read: retrieval count, tokens,
wall-clock, and an estimated USD cost — not a single "3×".
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from ..llm.base import LLMProvider
from ..retrieval.base import Document, Retriever

_CURRENT_NODE: ContextVar[str | None] = ContextVar("ragloop_node", default=None)

# Approximate USD per million tokens (input, output). Used only for estimates.
_MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-opus-4-6": (15.0, 75.0),
    "claude-haiku-4-5": (0.80, 4.0),
}


def estimate_usd(prompt_chars: int, completion_chars: int, model: str | None) -> float | None:
    """Rough dollar cost from char/4 token estimate. ``None`` if the model is unknown."""
    if not model:
        return None
    prices = _MODEL_PRICES.get(model)
    if prices is None:
        for key, val in _MODEL_PRICES.items():
            if key in model or model in key:
                prices = val
                break
    if prices is None:
        return None
    in_tok = prompt_chars / 4.0 / 1_000_000
    out_tok = completion_chars / 4.0 / 1_000_000
    return in_tok * prices[0] + out_tok * prices[1]


@dataclass
class NodeStats:
    name: str
    calls: int = 0
    latency_s: float = 0.0
    llm_calls: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0
    retrievals: int = 0

    @property
    def tokens(self) -> int:
        return max(0, (self.prompt_chars + self.completion_chars) // 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "calls": self.calls,
            "latency_s": round(self.latency_s, 6),
            "llm_calls": self.llm_calls,
            "tokens": self.tokens,
            "prompt_chars": self.prompt_chars,
            "completion_chars": self.completion_chars,
            "retrievals": self.retrievals,
        }


class Tracer:
    """Accumulates :class:`NodeStats` for a single query."""

    def __init__(self) -> None:
        self.nodes: dict[str, NodeStats] = {}
        self._started: float = time.perf_counter()

    def reset(self) -> None:
        self.nodes = {}
        self._started = time.perf_counter()

    def _node(self, name: str) -> NodeStats:
        stats = self.nodes.get(name)
        if stats is None:
            stats = NodeStats(name=name)
            self.nodes[name] = stats
        return stats

    @contextmanager
    def span(self, name: str) -> Iterator[NodeStats]:
        token = _CURRENT_NODE.set(name)
        stats = self._node(name)
        stats.calls += 1
        t0 = time.perf_counter()
        try:
            yield stats
        finally:
            stats.latency_s += time.perf_counter() - t0
            _CURRENT_NODE.reset(token)

    def record_llm(self, prompt_chars: int, completion_chars: int) -> None:
        name = _CURRENT_NODE.get() or "_unattributed"
        stats = self._node(name)
        stats.llm_calls += 1
        stats.prompt_chars += prompt_chars
        stats.completion_chars += completion_chars

    def record_retrieval(self) -> None:
        name = _CURRENT_NODE.get() or "_unattributed"
        self._node(name).retrievals += 1

    def snapshot(self, model: str | None = None) -> dict[str, Any]:
        prompt = sum(v.prompt_chars for v in self.nodes.values())
        completion = sum(v.completion_chars for v in self.nodes.values())
        return {
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "total_latency_s": round(time.perf_counter() - self._started, 6),
            "total_llm_calls": sum(v.llm_calls for v in self.nodes.values()),
            "total_tokens": (prompt + completion) // 4,
            "retrieval_count": sum(v.retrievals for v in self.nodes.values()),
            "estimated_usd": estimate_usd(prompt, completion, model),
        }


class TracedLLM(LLMProvider):
    """Delegating provider that attributes ``complete`` calls to the current span."""

    def __init__(self, inner: LLMProvider, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    @property
    def model(self) -> str | None:
        return getattr(self._inner, "model", None)

    def complete(self, system: str, prompt: str) -> str:
        response = self._inner.complete(system, prompt)
        self._tracer.record_llm(len(system) + len(prompt), len(response))
        return response


class TracedRetriever(Retriever):
    """Delegating retriever that counts search / chunk-read calls per span."""

    def __init__(self, inner: Retriever, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def add(self, documents: list[Document]) -> None:
        self._inner.add(documents)

    def semantic_search(self, query: str, k: int = 5) -> list[Document]:
        self._tracer.record_retrieval()
        return self._inner.semantic_search(query, k)

    def keyword_search(self, query: str, k: int = 5) -> list[Document]:
        self._tracer.record_retrieval()
        return self._inner.keyword_search(query, k)

    def get_chunk(self, doc_id: str) -> Document | None:
        self._tracer.record_retrieval()
        return self._inner.get_chunk(doc_id)
