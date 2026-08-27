"""Print a side-by-side comparison table of baseline vs RagLoop eval results.

Usage::

    python -m evals.report                       # reads evals/results.json
    python -m evals.report path/to/results.json  # custom results file
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

# (metric key, display label, True = higher is better)
_METRICS = [
    ("retrieval_recall",   "Retrieval Recall@k",  True),
    ("citation_accuracy",  "Citation Accuracy",   True),
    ("answer_similarity",  "Answer Similarity",   True),
    ("faithfulness",       "Faithfulness",        True),
    ("answer_relevancy",   "Answer Relevancy",    True),
    ("context_precision",  "Context Precision",   True),
    ("context_recall",     "Context Recall",      True),
    ("latency_s",          "Avg Latency (s)",     False),
    ("token_cost",         "Avg Token Cost",      False),
    ("retrieval_count",    "Avg Retrievals",      False),
    ("estimated_usd",      "Est. USD / query",    False),
    ("retries",            "Avg Retries",         False),
]

_COL_W = 24
_VAL_W = 11


def _avg(results: list[dict], key: str) -> float | None:
    vals = [r[key] for r in results if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _decline_rate(results: list[dict], answerable: bool) -> float | None:
    """Fraction of {answerable|unanswerable} questions the system declined."""
    subset = [r for r in results if r.get("answerable", True) is answerable]
    declined = [1.0 if r.get("declined") else 0.0 for r in subset]
    return sum(declined) / len(declined) if declined else None


def _fmt(val: float | None, precision: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{precision}f}"


def _delta(b: float | None, r: float | None, higher_better: bool) -> str:
    if b is None or r is None:
        return "N/A"
    diff = r - b
    sign = "+" if diff >= 0 else ""
    marker = ""
    if diff != 0:
        marker = " ▲" if (diff > 0) == higher_better else " ▼"
    return f"{sign}{diff:.2f}{marker}"


def print_table(baseline: list[dict], ragloop: list[dict]) -> None:
    sep = "─" * (_COL_W + _VAL_W * 2 + 14)
    header = (
        f"{'Metric':<{_COL_W}}  "
        f"{'Baseline':>{_VAL_W}}  "
        f"{'RagLoop':>{_VAL_W}}  "
        f"{'Δ (rag−base)':>{_VAL_W}}"
    )
    print()
    print(header)
    print(sep)
    for key, label, higher_better in _METRICS:
        b_val = _avg(baseline, key)
        r_val = _avg(ragloop, key)
        if b_val is None and r_val is None:
            continue  # hide metrics that weren't scored (e.g. RAGAS without --judge)
        prec = 3 if key == "latency_s" else 2
        row = (
            f"{label:<{_COL_W}}  "
            f"{_fmt(b_val, prec):>{_VAL_W}}  "
            f"{_fmt(r_val, prec):>{_VAL_W}}  "
            f"{_delta(b_val, r_val, higher_better):>{_VAL_W}}"
        )
        print(row)
    print(sep)

    # --- decline behavior (hallucination resistance) ---
    halluc_b = _decline_rate(baseline, answerable=False)   # higher = better (declined unanswerable)
    halluc_r = _decline_rate(ragloop, answerable=False)
    false_b = _decline_rate(baseline, answerable=True)     # lower = better (didn't refuse answerable)
    false_r = _decline_rate(ragloop, answerable=True)
    if halluc_b is not None or halluc_r is not None:
        print()
        print("Decline behavior (out-of-corpus questions)")
        print(sep)
        print(
            f"{'Hallucination resist.':<{_COL_W}}  "
            f"{_fmt(halluc_b):>{_VAL_W}}  {_fmt(halluc_r):>{_VAL_W}}  "
            f"{_delta(halluc_b, halluc_r, True):>{_VAL_W}}"
        )
        print(
            f"{'False-decline (ans.)':<{_COL_W}}  "
            f"{_fmt(false_b):>{_VAL_W}}  {_fmt(false_r):>{_VAL_W}}  "
            f"{_delta(false_b, false_r, False):>{_VAL_W}}"
        )
        print(sep)
        print("  Hallucination resist. = fraction of unanswerable Qs correctly declined (↑ better)")
        print("  False-decline = fraction of answerable Qs wrongly declined (↓ better)")

    skipped = [1.0 if r.get("critique_skipped") else 0.0 for r in ragloop]
    if skipped:
        print()
        print(
            f"  Critique skipped (gated): {sum(skipped) / len(skipped):.2f} "
            f"of RagLoop queries never entered the critic/re-loop"
        )
    print("  ▲ = improvement   ▼ = regression   (for cost metrics, lower is better)")
    print()
    _print_node_costs(ragloop)


def _print_node_costs(ragloop: list[dict]) -> None:
    """Average per-node breakdown across RagLoop queries (the '3× of what' table)."""
    totals: dict[str, dict[str, float]] = {}
    n = 0
    for r in ragloop:
        nodes = r.get("node_stats") or {}
        if not nodes:
            continue
        n += 1
        for name, stats in nodes.items():
            acc = totals.setdefault(
                name, {"calls": 0.0, "latency_s": 0.0, "tokens": 0.0, "retrievals": 0.0}
            )
            acc["calls"] += float(stats.get("calls") or 0)
            acc["latency_s"] += float(stats.get("latency_s") or 0)
            acc["tokens"] += float(stats.get("tokens") or 0)
            acc["retrievals"] += float(stats.get("retrievals") or 0)
    if not n:
        return
    print("Per-node cost (RagLoop averages)")
    sep = "─" * 62
    print(sep)
    print(f"{'Node':<14} {'calls':>8} {'latency_s':>12} {'tokens':>10} {'retrievals':>12}")
    print(sep)
    order = ["plan", "retrieve", "fuse", "score", "generate", "critique", "accept"]
    names = [x for x in order if x in totals] + [x for x in totals if x not in order]
    for name in names:
        acc = totals[name]
        print(
            f"{name:<14} {acc['calls']/n:8.2f} {acc['latency_s']/n:12.3f} "
            f"{acc['tokens']/n:10.1f} {acc['retrievals']/n:12.2f}"
        )
    print(sep)
    print()


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results.json"
    if not path.exists():
        print(f"[report] results file not found: {path}", file=sys.stderr)
        print("[report] run `python -m evals.runner` first", file=sys.stderr)
        sys.exit(1)
    all_results: list[dict] = json.loads(path.read_text())
    baseline = [r for r in all_results if r["pipeline"] == "baseline"]
    ragloop = [r for r in all_results if r["pipeline"] == "ragloop"]
    print_table(baseline, ragloop)


if __name__ == "__main__":
    main()
