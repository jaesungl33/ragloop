"""Offline tests for the eval regression harness (compare/summarize only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.harness import (  # noqa: E402
    compare_summaries,
    format_findings,
    regressions,
    summarize_pipeline,
)


def _row(**kwargs):
    base = {
        "pipeline": "ragloop",
        "retrieval_recall": 0.8,
        "citation_accuracy": 1.0,
        "token_cost": 100,
        "latency_s": 0.05,
        "retries": 0,
        "retrieval_count": 2,
        "node_stats": {
            "plan": {"calls": 1, "latency_s": 0.01, "tokens": 20, "retrievals": 0},
            "retrieve": {"calls": 1, "latency_s": 0.02, "tokens": 0, "retrievals": 2},
            "generate": {"calls": 1, "latency_s": 0.02, "tokens": 80, "retrievals": 0},
        },
    }
    base.update(kwargs)
    return base


def test_summarize_averages_hit_and_tokens():
    s = summarize_pipeline([
        _row(retrieval_recall=1.0, token_cost=100),
        _row(retrieval_recall=0.5, token_cost=200),
    ])
    assert s["n"] == 2
    assert s["hit_at_k"] == 0.75
    assert s["token_cost"] == 150.0
    assert s["nodes"]["plan"]["tokens"] == 20.0
    assert s["nodes"]["retrieve"]["retrievals"] == 2.0


def test_compare_passes_within_threshold():
    baseline = {"datasets": {"bundled": summarize_pipeline([_row()])}}
    current = {"datasets": {"bundled": summarize_pipeline([
        _row(retrieval_recall=0.78, token_cost=105),  # <10%
    ])}}
    failed = regressions(compare_summaries(current, baseline))
    assert failed == []


def test_compare_fails_hit_at_k_drop():
    baseline = {"datasets": {"rgb": summarize_pipeline([_row(retrieval_recall=1.0)])}}
    current = {"datasets": {"rgb": summarize_pipeline([_row(retrieval_recall=0.8)])}}
    failed = regressions(compare_summaries(current, baseline))
    assert any(f["metric"] == "hit_at_k" and f["dataset"] == "rgb" for f in failed)


def test_compare_fails_token_cost_up():
    baseline = {"datasets": {"hard": summarize_pipeline([_row(token_cost=100)])}}
    current = {"datasets": {"hard": summarize_pipeline([_row(token_cost=130)])}}
    failed = regressions(compare_summaries(current, baseline))
    assert any(f["metric"] == "token_cost" and f["dataset"] == "hard" for f in failed)


def test_compare_names_the_node_that_drove_cost():
    cheap = _row()
    expensive = _row()
    expensive["node_stats"] = dict(cheap["node_stats"])
    expensive["node_stats"]["generate"] = {
        "calls": 1, "latency_s": 0.02, "tokens": 160, "retrievals": 0,
    }
    expensive["token_cost"] = 180
    baseline = {"datasets": {"poisoned": summarize_pipeline([cheap])}}
    current = {"datasets": {"poisoned": summarize_pipeline([expensive])}}
    failed = regressions(compare_summaries(current, baseline))
    assert any(f.get("node") == "generate" and f["metric"] == "node_tokens" for f in failed)
    text = format_findings(failed)
    assert "poisoned" in text
    assert "generate" in text


def test_missing_baseline_dataset_fails():
    baseline = {"datasets": {"bundled": summarize_pipeline([_row()]), "hard": summarize_pipeline([_row()])}}
    current = {"datasets": {"bundled": summarize_pipeline([_row()])}}
    failed = regressions(compare_summaries(current, baseline))
    assert any(f["dataset"] == "hard" and "missing" in (f.get("note") or "") for f in failed)


def test_new_dataset_does_not_fail():
    baseline = {"datasets": {"bundled": summarize_pipeline([_row()])}}
    current = {
        "datasets": {
            "bundled": summarize_pipeline([_row()]),
            "popqa": summarize_pipeline([_row()]),
        }
    }
    failed = regressions(compare_summaries(current, baseline))
    assert failed == []
