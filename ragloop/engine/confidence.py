"""Cheap retrieval-confidence score (no LLM).

Gates the critique / re-loop: when top-k already covers the query well, skip
the self-correction path. This is the same idea as CRAG's retrieval evaluator
and FLARE's low-confidence trigger, implemented as term overlap so the suite
stays offline.
"""
from __future__ import annotations

import math
import re

_STOP = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "am", "do", "does", "did", "will", "would", "can", "could", "should",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "this", "that", "these", "those", "it", "its", "you", "your", "we", "our",
    "they", "their", "i", "me", "my", "not", "no", "yes", "have", "has", "had",
    "about", "into", "over", "after", "before", "than", "then", "so", "too",
    "very", "just", "also", "only", "own", "same", "other", "some", "any",
    "there", "here", "please", "tell", "give",
})

_TOKEN = re.compile(r"[a-z0-9]+")


def content_tokens(text: str) -> list[str]:
    """Content words (stopwords and tiny tokens stripped)."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 2]


def token_in_blob(token: str, blob: str) -> bool:
    if token in blob:
        return True
    # crude plural: "refunds" ↔ "refund"
    if len(token) > 4 and token.endswith("s") and token[:-1] in blob:
        return True
    return False


def retrieval_confidence(query: str, docs: list[dict], k: int | None = None) -> float:
    """Evidence-sufficiency score in ``[0, 1]``.

    Combines query-term coverage in the top-k texts with a weak signal from
    retriever scores when present. Short queries (≤3 content tokens) get a
    boost if *any* content token hits — otherwise a 2-word in-corpus question
    would look "insufficient" and never skip the critic.
    """
    if not docs:
        return 0.0
    ranked = docs if k is None else docs[:k]
    qtoks = content_tokens(query)
    if not qtoks:
        return 0.0
    blob = " ".join((d.get("text") or "") for d in ranked).lower()
    covered = sum(1 for t in qtoks if token_in_blob(t, blob))
    coverage = covered / len(qtoks)
    if len(qtoks) <= 3 and covered >= 1:
        coverage = max(coverage, 0.85)

    scores = [float(d["score"]) for d in ranked if isinstance(d.get("score"), (int, float))]
    score_signal = 0.0
    if scores:
        m = max(scores)
        score_signal = m if 0.0 <= m <= 1.0 else (1.0 - math.exp(-m / 3.0))

    return max(0.0, min(1.0, 0.75 * coverage + 0.25 * score_signal))
