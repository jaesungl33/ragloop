"""Regression harness: run labelled slices through ragloop, compare to a baseline.

This is a plain script that *imports ragloop as a library*. It does not
orchestrate via the ragloop graph — that would be circular (using the
system under test to run its own eval). Claude Code / CI is the orchestrator.

Usage::

    python eval_harness.py --offline --out results.json
    python eval_harness.py --offline --out results.json --compare evals/baseline.json
    python -m evals.harness --offline --write-baseline evals/baseline.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Cost / quality keys the gate cares about. Latency is reported but not gated:
# wall-clock is machine-dependent and would false-fail CI vs a laptop baseline.
_QUALITY_HIGHER = ("hit_at_k",)
_COST_LOWER = ("token_cost",)
DEFAULT_THRESHOLD = 0.10

# Clean / noisy / adversarial / long-tail / multi-hop. Fixtures only when --offline.
DEFAULT_SLICES: tuple[dict[str, Any], ...] = (
    {"dataset": "bundled"},
    {"dataset": "hard"},
    {"dataset": "hotpotqa"},
    {"dataset": "rgb", "noise_ratio": 0.8},
    {"dataset": "popqa", "bucket": "tail"},
    {"dataset": "poisoned"},
)


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _round(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    return round(val, ndigits)


def summarize_pipeline(rows: list[dict]) -> dict[str, Any]:
    """Compact per-pipeline numbers: Hit@K, cost, per-node tokens/latency."""
    hit_vals = [r["retrieval_recall"] for r in rows if r.get("retrieval_recall") is not None]
    hit_at_k = sum(hit_vals) / len(hit_vals) if hit_vals else None

    nodes: dict[str, dict[str, float]] = {}
    n_traced = 0
    for r in rows:
        stats = r.get("node_stats") or {}
        if not stats:
            continue
        n_traced += 1
        for name, ns in stats.items():
            acc = nodes.setdefault(
                name, {"calls": 0.0, "latency_s": 0.0, "tokens": 0.0, "retrievals": 0.0}
            )
            acc["calls"] += float(ns.get("calls") or 0)
            acc["latency_s"] += float(ns.get("latency_s") or 0)
            acc["tokens"] += float(ns.get("tokens") or 0)
            acc["retrievals"] += float(ns.get("retrievals") or 0)
    node_avgs = {}
    if n_traced:
        for name, acc in nodes.items():
            node_avgs[name] = {
                "calls": round(acc["calls"] / n_traced, 4),
                "latency_s": round(acc["latency_s"] / n_traced, 6),
                "tokens": round(acc["tokens"] / n_traced, 2),
                "retrievals": round(acc["retrievals"] / n_traced, 4),
            }

    return {
        "n": len(rows),
        "hit_at_k": _round(hit_at_k),
        "citation_accuracy": _round(_avg(rows, "citation_accuracy")),
        "token_cost": _round(_avg(rows, "token_cost"), 2),
        "latency_s": _round(_avg(rows, "latency_s"), 4),
        "retries": _round(_avg(rows, "retries"), 4),
        "retrieval_count": _round(_avg(rows, "retrieval_count"), 4),
        "nodes": node_avgs,
    }


def _rel_change(old: float, new: float) -> float:
    if old == 0:
        return 0.0 if new == 0 else 1.0
    return (new - old) / abs(old)


def compare_summaries(
    current: dict[str, Any],
    baseline: dict[str, Any],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict[str, Any]]:
    """Diff current vs last-known-good. ``fail: true`` means >threshold regression."""
    findings: list[dict[str, Any]] = []
    cur_ds = current.get("datasets") or {}
    base_ds = baseline.get("datasets") or {}

    for name, cur in cur_ds.items():
        base = base_ds.get(name)
        if not base:
            findings.append({
                "dataset": name,
                "metric": None,
                "fail": False,
                "note": "no baseline row (new dataset)",
            })
            continue

        for key in _QUALITY_HIGHER:
            c, b = cur.get(key), base.get(key)
            if c is None or b is None:
                continue
            change = _rel_change(float(b), float(c))
            # Quality drop: new is lower. -0.10 is a 10% regression.
            findings.append({
                "dataset": name,
                "metric": key,
                "baseline": b,
                "current": c,
                "rel_change": round(change, 4),
                "fail": change < -threshold,
                "node": None,
            })

        for key in _COST_LOWER:
            c, b = cur.get(key), base.get(key)
            if c is None or b is None:
                continue
            change = _rel_change(float(b), float(c))
            findings.append({
                "dataset": name,
                "metric": key,
                "baseline": b,
                "current": c,
                "rel_change": round(change, 4),
                "fail": change > threshold,
                "node": None,
            })

        cur_nodes = cur.get("nodes") or {}
        base_nodes = base.get("nodes") or {}
        for node, bstats in base_nodes.items():
            cstats = cur_nodes.get(node) or {}
            btok, ctok = bstats.get("tokens"), cstats.get("tokens")
            if btok is None or ctok is None:
                continue
            btok, ctok = float(btok), float(ctok)
            if btok == 0:
                # A previously-free node starting to spend is a real cost signal.
                if ctok > 0:
                    findings.append({
                        "dataset": name,
                        "metric": "node_tokens",
                        "node": node,
                        "baseline": btok,
                        "current": ctok,
                        "rel_change": 1.0,
                        "fail": True,
                        "note": "node previously had 0 tokens",
                    })
                continue
            change = _rel_change(btok, ctok)
            findings.append({
                "dataset": name,
                "metric": "node_tokens",
                "node": node,
                "baseline": btok,
                "current": ctok,
                "rel_change": round(change, 4),
                "fail": change > threshold,
            })

    missing = [n for n in base_ds if n not in cur_ds]
    for name in missing:
        findings.append({
            "dataset": name,
            "metric": None,
            "fail": True,
            "note": "dataset present in baseline but missing from this run",
        })
    return findings


def regressions(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [f for f in findings if f.get("fail")]


def format_findings(findings: list[dict[str, Any]]) -> str:
    failed = regressions(findings)
    if not failed:
        return "No cost or Hit@K regression above the threshold."
    lines = ["Regressions (>10% cost up or Hit@K down):"]
    for f in failed:
        node = f" node={f['node']}" if f.get("node") else ""
        metric = f.get("metric") or "missing"
        if f.get("baseline") is not None:
            lines.append(
                f"  - {f['dataset']}.{metric}{node}: "
                f"{f['baseline']} -> {f['current']} "
                f"(rel {f.get('rel_change', 0):+.1%})"
            )
        else:
            lines.append(f"  - {f['dataset']}: {f.get('note', metric)}")
    return "\n".join(lines)


def run_slices(
    slices: list[dict[str, Any]],
    *,
    provider: str = "offline",
    model: str | None = None,
) -> dict[str, Any]:
    """Run each slice through ragloop (via evals.runner.run_eval) and summarize."""
    from .runner import run_eval  # noqa: PLC0415

    datasets: dict[str, Any] = {}
    for spec in slices:
        name = spec["dataset"]
        extra = {k: v for k, v in spec.items() if k != "dataset"}
        print(f"[harness] slice={name} {extra or ''}".rstrip())
        bundle = run_eval(name, provider=provider, model=model, **extra)
        summary = summarize_pipeline(bundle["ragloop"])
        summary["split"] = bundle["split"]
        summary["n_docs"] = bundle["n_docs"]
        datasets[bundle["dataset"]] = summary
    return {
        "mode": provider,
        "model": model,
        "datasets": datasets,
    }


def _parse_slices(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return [dict(s) for s in DEFAULT_SLICES]
    out: list[dict[str, Any]] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        match = next((dict(s) for s in DEFAULT_SLICES if s["dataset"] == name), None)
        out.append(match or {"dataset": name})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ragloop over difficulty-graded slices and gate regressions."
    )
    parser.add_argument(
        "--out",
        default="results.json",
        help="Where to write the summary JSON (default: results.json).",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="Path to last-known-good baseline.json. Exit 1 if cost or Hit@K "
        "regressed more than --threshold on any dataset.",
    )
    parser.add_argument(
        "--write-baseline",
        default=None,
        help="Also write this run as a new baseline file (intentional update).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Relative regression threshold (default 0.10 = 10%%).",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated slice names (default: bundled,hard,hotpotqa,rgb,popqa,poisoned).",
    )
    parser.add_argument(
        "--llm",
        choices=["auto", "anthropic", "ollama", "offline"],
        default="offline",
        help="LLM for the run. Default offline so CI stays free and reproducible.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force the fake LLM (same as --llm offline).",
    )
    args = parser.parse_args(argv)
    provider = "offline" if args.offline else args.llm
    slices = _parse_slices(args.datasets)

    summary = run_slices(slices, provider=provider, model=args.model)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[harness] wrote {out_path}")

    if args.write_baseline:
        Path(args.write_baseline).write_text(json.dumps(summary, indent=2))
        print(f"[harness] wrote baseline {args.write_baseline}")

    if args.compare:
        base_path = Path(args.compare)
        if not base_path.exists():
            print(f"[harness] baseline not found: {base_path}", file=sys.stderr)
            return 2
        baseline = json.loads(base_path.read_text())
        findings = compare_summaries(summary, baseline, threshold=args.threshold)
        report = format_findings(findings)
        print(report)
        failed = regressions(findings)
        if failed:
            print(f"[harness] FAIL ({len(failed)} regression(s))", file=sys.stderr)
            return 1
        print("[harness] PASS (no regression above threshold)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
