"""Assemble the nodes into a LangGraph state machine.

    plan -> retrieve -> fuse -> score -> generate --(low conf)--> critique --(grounded?)--> END
                                            \\-(high conf)--> accept --> END
                ^-----------------------------------------------(retry)----'

The score node is a cheap evidence-sufficiency check. Critique is an external
overlap/conflict test, not a self-grade. The back-edge from critique to
retrieve is still what classic linear RAG cannot express; gating means most
clean queries never pay for it.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any

from .nodes import (
    Deps,
    accept,
    critique,
    fuse,
    generate,
    plan,
    retrieve,
    route_after_critic,
    route_after_generate,
    score,
)
from .state import GraphState
from .trace import TracedLLM, TracedRetriever


def build_graph(deps: Deps):
    from langgraph.graph import END, StateGraph

    tracer = deps.tracer
    traced = deps
    if not isinstance(deps.llm, TracedLLM):
        traced = replace(traced, llm=TracedLLM(deps.llm, tracer))
    if not isinstance(deps.retriever, TracedRetriever):
        traced = replace(traced, retriever=TracedRetriever(deps.retriever, tracer))

    def wrap(name: str, fn):
        bound = partial(fn, deps=traced)

        def node(state: GraphState):
            with tracer.span(name):
                return bound(state)

        node.__name__ = name
        return node

    g = StateGraph(GraphState)
    g.add_node("plan", wrap("plan", plan))
    g.add_node("retrieve", wrap("retrieve", retrieve))
    g.add_node("fuse", wrap("fuse", fuse))
    g.add_node("score", wrap("score", score))
    g.add_node("generate", wrap("generate", generate))
    g.add_node("critique", wrap("critique", critique))
    g.add_node("accept", wrap("accept", accept))

    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "fuse")
    g.add_edge("fuse", "score")
    g.add_edge("score", "generate")
    g.add_conditional_edges(
        "generate",
        route_after_generate,
        {"accept": "accept", "critique": "critique"},
    )
    g.add_edge("accept", END)
    g.add_conditional_edges(
        "critique",
        route_after_critic,
        {"retry": "retrieve", "done": END},
    )
    return g.compile()


class RagLoop:
    """High-level entry point. Construct once, call :meth:`ask` repeatedly."""

    def __init__(self, deps: Deps, max_attempts: int = 2) -> None:
        self.deps = deps
        self.max_attempts = max_attempts
        self._graph = build_graph(deps)

    def ask(self, query: str) -> dict[str, Any]:
        self.deps.tracer.reset()
        initial: GraphState = {
            "query": query,
            "attempts": 0,
            "max_attempts": self.max_attempts,
        }
        final = self._graph.invoke(initial)
        grade = final.get("grade") or {}
        model = getattr(self.deps.llm, "model", None)
        return {
            "answer": final.get("answer", ""),
            "grounded": grade.get("grounded"),
            "attempts": final.get("attempts"),
            "sources": [d["id"] for d in final.get("retrieved", [])],
            "retrieval_confidence": final.get("retrieval_confidence"),
            "critique_skipped": bool(grade.get("skipped")),
            "conflicts": grade.get("conflicts") or [],
            "trace": self.deps.tracer.snapshot(model=model),
        }
