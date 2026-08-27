"""The nodes of the agentic loop.

Each node is a plain function of (state, deps) -> partial state update. Keeping
them free of framework glue makes them unit-testable in isolation and easy to
reason about. ``deps`` carries the retriever and the LLM provider so nothing is
hardwired.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import LLMProvider
from ..retrieval.base import Document, Retriever
from .confidence import retrieval_confidence
from .grounding import check_grounding
from .state import GraphState
from .trace import Tracer

log = logging.getLogger("ragloop.engine")


@dataclass
class Deps:
    retriever: Retriever
    llm: LLMProvider
    k: int = 5
    # When overlap is strong but citations are missing: fail open (accept) or
    # fail closed (reject → retry / honest failure). Open is the friendlier
    # default; closed is the safer choice for high-stakes use.
    fail_closed: bool = False
    # Skip critique/re-loop when retrieval_confidence >= this. None = always
    # run the critic (the old behaviour; useful for ablations and retry tests).
    confidence_threshold: float | None = 0.5
    # Always run the critic and flag numeric disagreements across sources
    # (PoisonedRAG-style robustness). Disables confidence gating.
    robustness_check: bool = False
    tracer: Tracer = field(default_factory=Tracer)


def _parse_json(text: str, default: Any) -> Any:
    """Best-effort JSON parse that tolerates code fences and stray prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lstrip().lower().startswith("json"):
            cleaned = cleaned.lstrip()[4:]
    start = cleaned.find("{")
    arr = cleaned.find("[")
    if arr != -1 and (start == -1 or arr < start):
        start = arr
    if start == -1:
        return default
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    try:
        return json.loads(cleaned[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return default


# --- Nodes -----------------------------------------------------------------

def plan(state: GraphState, deps: Deps) -> dict[str, Any]:
    system = (
        "You decompose a user question into 1-4 concrete retrieval sub-tasks. "
        "Simple questions get one sub-task. Respond ONLY with a JSON array of "
        "short search strings, nothing else."
    )
    raw = deps.llm.complete(system, state["query"])
    subtasks = _parse_json(raw, default=[state["query"]])
    if not isinstance(subtasks, list) or not subtasks:
        subtasks = [state["query"]]
    subtasks = [str(s) for s in subtasks][:4]
    log.debug("plan: %d sub-task(s): %s", len(subtasks), subtasks)
    return {"subtasks": subtasks}


def retrieve(state: GraphState, deps: Deps) -> dict[str, Any]:
    """Agentic step: pick a strategy per sub-task, blend lexical + semantic."""
    seen: dict[str, Document] = {}
    feedback = state.get("feedback", "")
    # Always search the original question alongside the planner's sub-tasks, so
    # decomposition can only *add* recall, never lose the chunk a direct search
    # would have found. (Benchmarks showed weak planners hurting simple queries.)
    tasks = list(state.get("subtasks") or [])
    if state["query"] not in tasks:
        tasks.insert(0, state["query"])
    for task in tasks:
        # Blend lexical (exact terms) and semantic (meaning) for each task.
        lexical = deps.retriever.keyword_search(task, k=deps.k)
        semantic = deps.retriever.semantic_search(task, k=deps.k)
        for doc in lexical + semantic:
            if doc.id not in seen:
                seen[doc.id] = doc
    docs = list(seen.values())
    # If the critic asked for more, widen by reading full chunks of top hits.
    if feedback:
        for doc in docs[: deps.k]:
            full = deps.retriever.get_chunk(doc.id)
            if full:
                seen[full.id] = full
    log.debug("retrieve: %d unique doc(s) over %d task(s)%s",
              len(seen), len(tasks), " (+full-chunk widen)" if feedback else "")
    return {"retrieved": [d.to_dict() for d in seen.values()]}


def fuse(state: GraphState, deps: Deps) -> dict[str, Any]:
    """Deduplicate, rank by score, and trim to a diverse top set (MMR-lite)."""
    docs = state.get("retrieved", [])
    # Sort by score desc (None last).
    docs = sorted(docs, key=lambda d: (d.get("score") is not None, d.get("score") or 0), reverse=True)
    # Simple diversity pass: drop near-identical text prefixes.
    kept: list[dict[str, Any]] = []
    prefixes: set[str] = set()
    for d in docs:
        prefix = (d.get("text") or "")[:120]
        if prefix in prefixes:
            continue
        prefixes.add(prefix)
        kept.append(d)
        if len(kept) >= deps.k:
            break
    return {"retrieved": kept}


def score(state: GraphState, deps: Deps) -> dict[str, Any]:
    """Cheap evidence-sufficiency check that gates the critique/re-loop."""
    conf = retrieval_confidence(state["query"], state.get("retrieved", []), k=deps.k)
    threshold = deps.confidence_threshold
    skip = False
    if threshold is not None and not deps.robustness_check:
        skip = conf >= threshold and state.get("attempts", 0) == 0
    log.debug("score: confidence=%.3f skip_critique=%s", conf, skip)
    return {"retrieval_confidence": conf, "skip_critique": skip}


def generate(state: GraphState, deps: Deps) -> dict[str, Any]:
    context_blocks = []
    for d in state.get("retrieved", []):
        context_blocks.append(f"[source:{d['id']}] {d['text']}")
    context = "\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"
    system = (
        "Answer the question using ONLY the provided sources. Cite each claim "
        "inline as [source:ID]. If the sources do not contain the answer, say "
        "so plainly. Do not use outside knowledge."
    )
    prompt = f"Sources:\n{context}\n\nQuestion: {state['query']}"
    answer = deps.llm.complete(system, prompt)
    return {"answer": answer, "attempts": state.get("attempts", 0) + 1}


def accept(state: GraphState, deps: Deps) -> dict[str, Any]:
    """High-confidence path: skip critique. ``deps`` kept so the signature matches siblings."""
    del deps
    conf = state.get("retrieval_confidence", 0.0)
    return {
        "grade": {
            "grounded": True,
            "reason": f"high retrieval confidence ({conf:.2f}); critique skipped",
            "skipped": True,
            "method": "gated",
        }
    }


def critique(state: GraphState, deps: Deps) -> dict[str, Any]:
    """External overlap / conflict check — not a self-grade."""
    grade = check_grounding(
        state.get("answer", ""),
        state.get("retrieved", []),
        fail_closed=deps.fail_closed,
        detect_conflict=deps.robustness_check,
    )
    feedback = "" if grade.get("grounded") else grade.get("reason", "answer not grounded")
    log.debug("critique: grounded=%s attempt=%d reason=%r",
              grade.get("grounded"), state.get("attempts", 0), grade.get("reason"))
    return {"grade": grade, "feedback": feedback}


def route_after_generate(state: GraphState) -> str:
    """Conditional edge: skip the critic when retrieval already looks sufficient."""
    return "accept" if state.get("skip_critique") else "critique"


def route_after_critic(state: GraphState) -> str:
    """Conditional edge: loop back to retrieval, or finish."""
    grounded = state.get("grade", {}).get("grounded", True)
    attempts = state.get("attempts", 0)
    max_attempts = state.get("max_attempts", 2)
    if grounded or attempts >= max_attempts:
        return "done"
    return "retry"
