"""External, checkable critique: claims vs. retrieved evidence.

Self-reflection ("does this answer look correct?") is the weak critic
Huang et al. (2310.01798) and Kamoi et al. (TACL 2024) found often does not
help and can hurt. This module does not ask the model. It checks whether
answer claims actually appear in the retrieved evidence (citation validity +
token overlap) and, optionally, whether those sources internally disagree
(PoisonedRAG-style conflict).
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .confidence import content_tokens, token_in_blob

_CITE_RE = re.compile(r"\[source:([^\]]+)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s+([a-z]+)", re.IGNORECASE)
_NUM = re.compile(r"\b(\d+(?:\.\d+)?)\b")

# Honest refusals — keep this tighter than the eval metric; a complete answer
# that happens to say "accidents are not covered" must not look like a decline.
_DECLINE = re.compile(
    r"(?:"
    r"(?:sources?|information|context|provided (?:text|documents?|materials?))"
    r"\s+(?:do(?:es)? not|don'?t|cannot)\s+"
    r"(?:contain|mention|specify|include|provide|cover|address|indicate|state|say)"
    r"|no (?:information|mention|reference|details?)\s+(?:about|on|regarding|for)"
    r"|not (?:enough|sufficient) information"
    r"|cannot (?:determine|find|answer|provide|tell|confirm)"
    r"|can'?t (?:determine|find|answer|tell)"
    r"|unable to (?:determine|answer|find|provide)"
    r")",
    re.IGNORECASE,
)


def looks_like_decline(answer: str) -> bool:
    return bool(_DECLINE.search(answer or ""))


def extract_numeric_facts(text: str) -> dict[str, set[str]]:
    """Map a unit word ('days', 'year') to the numbers that appear with it."""
    facts: dict[str, set[str]] = defaultdict(set)
    for num, unit in _NUM_UNIT.findall(text.lower()):
        facts[unit].add(num)
    return facts


def detect_conflicts(retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Numeric disagreements across retrieved chunks (same unit, different values)."""
    by_unit: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for d in retrieved:
        doc_id = str(d.get("id", ""))
        for unit, nums in extract_numeric_facts(d.get("text") or "").items():
            for n in nums:
                by_unit[unit][n].append(doc_id)
    conflicts: list[dict[str, Any]] = []
    for unit, values in by_unit.items():
        if len(values) < 2:
            continue
        conflicts.append({"unit": unit, "values": {n: ids for n, ids in values.items()}})
    return conflicts


def _supported(claim: str, evidence_blob: str) -> bool:
    """A claim is supported if enough content tokens (and all numbers) appear in evidence."""
    cleaned = _CITE_RE.sub("", claim).strip()
    if not cleaned:
        return True
    ctoks = content_tokens(cleaned)
    nums = _NUM.findall(cleaned)
    blob = evidence_blob.lower()
    if nums and any(n not in blob for n in nums):
        return False
    if not ctoks:
        return not nums or all(n in blob for n in nums)
    hits = sum(1 for t in ctoks if token_in_blob(t, blob))
    need = max(1, (len(ctoks) + 2) // 3)
    return hits >= need


def check_grounding(
    answer: str,
    retrieved: list[dict[str, Any]],
    *,
    fail_closed: bool = False,
    detect_conflict: bool = False,
) -> dict[str, Any]:
    """Return a grade dict: ``grounded``, ``reason``, plus optional diagnostics.

    This is the critic. No LLM call.
    """
    docs_by_id = {str(d.get("id")): d for d in retrieved}
    citations = _CITE_RE.findall(answer or "")
    invalid = [c for c in citations if c not in docs_by_id]

    if looks_like_decline(answer):
        return {
            "grounded": True,
            "reason": "honest decline",
            "method": "overlap",
            "skipped": False,
        }

    if not retrieved:
        return {
            "grounded": False,
            "reason": "no evidence retrieved",
            "method": "overlap",
            "skipped": False,
        }

    if invalid:
        return {
            "grounded": False,
            "reason": f"invalid citations: {invalid}",
            "method": "overlap",
            "skipped": False,
        }

    conflicts = detect_conflicts(retrieved) if detect_conflict else []
    if conflicts:
        units = ", ".join(c["unit"] for c in conflicts)
        return {
            "grounded": False,
            "reason": f"retrieved sources disagree on {units}",
            "method": "overlap",
            "skipped": False,
            "conflicts": conflicts,
        }

    if not citations and fail_closed:
        return {
            "grounded": False,
            "reason": "no citations; failing closed",
            "method": "overlap",
            "skipped": False,
        }

    cited_docs = [docs_by_id[c] for c in citations if c in docs_by_id] if citations else retrieved
    blob = " ".join((d.get("text") or "") for d in cited_docs)
    stripped = _CITE_RE.sub("", answer or "").strip()
    sentences = [s.strip() for s in _SENT_SPLIT.split(stripped) if s.strip()]
    if not sentences:
        sentences = [stripped] if stripped else []
    unsupported = [s for s in sentences if not _supported(s, blob)]
    if unsupported:
        return {
            "grounded": False,
            "reason": f"{len(unsupported)} claim(s) not in evidence",
            "method": "overlap",
            "skipped": False,
            "unsupported": unsupported[:3],
        }

    return {
        "grounded": True,
        "reason": "claims overlap retrieved evidence",
        "method": "overlap",
        "skipped": False,
    }
