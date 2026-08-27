"""Evals runner: compare BaselineRAG vs RagLoop over the bundled question set.

Usage::

    python -m evals.runner           # tries ANTHROPIC_API_KEY; falls back to offline
    python -m evals.runner --offline # force in-memory fake LLM (no API key needed)

Results are written to evals/results.json so report.py can be run separately.

Metrics
-------
citation_accuracy   Pure-Python; always runs. Fraction of [source:ID] citations
                    in the answer that are actually present in the retrieved set.
faithfulness        LLM-judged (RAGAS). Measures grounding in context, NOT
                    factual truth. Requires ragas + API key.
answer_relevancy    LLM-judged (RAGAS). How well the answer addresses the question.
context_precision   LLM-judged (RAGAS). Fraction of retrieved chunks that matter.
context_recall      LLM-judged (RAGAS). Fraction of relevant chunks retrieved.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "examples"))

from ragloop import Deps, LLMProvider, RagLoop  # noqa: E402

from .baseline import BaselineRAG, NaiveRAG  # noqa: E402

_CITE_RE = re.compile(r"\[source:([^\]]+)\]")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class RunResult:
    pipeline: str
    question: str
    answer: str
    sources: list[str]
    contexts: list[str]
    ground_truth: str
    latency_s: float
    token_cost: int
    retries: int
    retrieval_count: int = 0
    estimated_usd: float | None = None
    retrieval_confidence: float | None = None
    critique_skipped: bool | None = None
    node_stats: dict | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    citation_accuracy: float | None = None


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

class TracingLLM(LLMProvider):
    """Wraps any LLMProvider to track approximate token usage between resets."""

    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.call_count: int = 0
        self.total_chars: int = 0

    def complete(self, system: str, prompt: str) -> str:
        response = self._inner.complete(system, prompt)
        self.call_count += 1
        self.total_chars += len(system) + len(prompt) + len(response)
        return response

    def reset(self) -> None:
        self.call_count = 0
        self.total_chars = 0

    @property
    def token_cost(self) -> int:
        return max(1, self.total_chars // 4)


# ---------------------------------------------------------------------------
# Offline LLM
# ---------------------------------------------------------------------------

class _OfflineLLM(LLMProvider):
    """Deterministic fake for --offline mode.

    Unlike EchoLLM from quickstart.py, this one actually reads the context
    passed to the generator and cites a real retrieved source — producing
    non-trivial citation_accuracy values without any API call.
    """

    def complete(self, system: str, prompt: str) -> str:
        if "decompose" in system:
            last_line = prompt.strip().splitlines()[-1][:80].replace('"', '\\"')
            return f'["{last_line}"]'
        if "grade" in system:
            return '{"grounded": true, "reason": "supported"}'
        # Generator: find sources in context and cite the first one
        sources = _CITE_RE.findall(prompt)
        if sources:
            src = sources[0]
            match = re.search(
                rf"\[source:{re.escape(src)}\]\s*([^.!?]+[.!?])", prompt
            )
            snippet = match.group(1).strip() if match else "See the source for details."
            return f"{snippet} [source:{src}]"
        return "The provided sources do not contain information about this question."


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(
    name: str,
    ask_fn,
    questions: list,
    tracing_llm: TracingLLM,
    retriever,
) -> list[RunResult]:
    results: list[RunResult] = []
    for q in questions:
        tracing_llm.reset()
        t0 = time.perf_counter()
        raw = ask_fn(q["question"])
        latency = time.perf_counter() - t0

        # Baseline returns contexts directly; RagLoop returns source IDs only —
        # reconstruct context text via get_chunk so RAGAS has what it needs.
        if "contexts" in raw:
            contexts: list[str] = raw["contexts"]
        else:
            contexts = []
            for sid in raw.get("sources", []):
                doc = retriever.get_chunk(sid)
                if doc:
                    contexts.append(doc.text)

        results.append(RunResult(
            pipeline=name,
            question=q["question"],
            answer=raw["answer"],
            sources=raw.get("sources", []),
            contexts=contexts,
            ground_truth=q["ground_truth"],
            latency_s=latency,
            token_cost=tracing_llm.token_cost,
            retries=max(0, raw.get("attempts", 1) - 1),
            retrieval_count=int((raw.get("trace") or {}).get("retrieval_count") or 0),
            estimated_usd=(raw.get("trace") or {}).get("estimated_usd"),
            retrieval_confidence=raw.get("retrieval_confidence"),
            critique_skipped=raw.get("critique_skipped"),
            node_stats=(raw.get("trace") or {}).get("nodes"),
        ))
    return results


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_citation_accuracy(results: list[RunResult]) -> None:
    for r in results:
        cited = set(_CITE_RE.findall(r.answer))
        if not cited:
            r.citation_accuracy = 1.0
        else:
            r.citation_accuracy = len(cited & set(r.sources)) / len(cited)


def _score_with_ragas(results: list[RunResult]) -> None:
    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate  # type: ignore
        from ragas.metrics import (  # type: ignore
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        print("[ragas] package not installed — skipping LLM-judged metrics")
        return

    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        print("[ragas] no API key found — skipping LLM-judged metrics")
        return

    data = {
        "question": [r.question for r in results],
        "answer": [r.answer for r in results],
        "contexts": [r.contexts for r in results],
        "ground_truth": [r.ground_truth for r in results],
    }
    try:
        dataset = Dataset.from_dict(data)
        scores = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        df = scores.to_pandas()
        for i, r in enumerate(results):
            for attr in (
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            ):
                if attr in df.columns:
                    val = df.iloc[i][attr]
                    try:
                        fval = float(val)
                        if fval == fval:  # skip NaN
                            setattr(r, attr, fval)
                    except (TypeError, ValueError):
                        pass
    except Exception as exc:
        print(f"[ragas] scoring failed: {exc}")


def _score_with_deepeval(results: list[RunResult]) -> None:
    try:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric  # type: ignore
        from deepeval.test_case import LLMTestCase  # type: ignore
    except ImportError:
        print("[deepeval] package not installed — skipping")
        return

    for r in results:
        case = LLMTestCase(
            input=r.question,
            actual_output=r.answer,
            expected_output=r.ground_truth,
            retrieval_context=r.contexts,
        )
        if r.faithfulness is None:
            try:
                m = FaithfulnessMetric(threshold=0.5)
                m.measure(case)
                r.faithfulness = float(m.score)
            except Exception:
                pass
        if r.answer_relevancy is None:
            try:
                m = AnswerRelevancyMetric(threshold=0.5)
                m.measure(case)
                r.answer_relevancy = float(m.score)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_llm(provider: str, model: str | None) -> LLMProvider:
    """provider: 'auto' | 'anthropic' | 'ollama' | 'offline'."""
    if provider == "offline":
        return _OfflineLLM()
    if provider == "ollama":
        from ragloop.llm.ollama_provider import OllamaProvider  # noqa: PLC0415
        m = model or "llama3.2:3b"
        print(f"[runner] using OllamaProvider (local, model={m})")
        return OllamaProvider(model=m)
    if provider == "anthropic" or (provider == "auto" and os.environ.get("ANTHROPIC_API_KEY")):
        from ragloop.llm.anthropic_provider import AnthropicProvider  # noqa: PLC0415
        m = model or "claude-sonnet-4-6"
        print(f"[runner] using AnthropicProvider (model={m})")
        return AnthropicProvider(model=m)
    print("[runner] no real LLM selected/available — falling back to offline LLM")
    return _OfflineLLM()


# ---------------------------------------------------------------------------
# One dataset
# ---------------------------------------------------------------------------

def run_eval(
    dataset_name: str,
    *,
    provider: str = "offline",
    model: str | None = None,
    judge: bool = False,
    always_critique: bool = False,
    confidence_threshold: float = 0.5,
    robustness_check: bool = False,
    naive_baseline: bool = False,
    limit: int = 50,
    noise_ratio: float = 0.8,
    poisoned_n: int = 5,
    bucket: str | None = None,
) -> dict[str, Any]:
    """Run baseline + RagLoop over one adapter. Returns scored result dicts.

    This is a plain library function (imports ragloop; does not *use* the
    ragloop graph as an orchestrator). The CLI and ``eval_harness`` both call it.
    """
    from .datasets import get_adapter  # noqa: PLC0415
    from .metrics import score_deterministic  # noqa: PLC0415

    adapter = get_adapter(
        dataset_name,
        offline=provider == "offline",
        limit=limit,
        noise_ratio=noise_ratio,
        n_poison=poisoned_n,
        bucket=bucket,
    )
    docs, questions = adapter.documents(), adapter.questions()

    # --- shared retriever: real Chroma vector store, free local embeddings ---
    from ragloop.retrieval.chroma_retriever import ChromaRetriever  # noqa: PLC0415

    collection = f"ragloop_evals_{adapter.name}_{adapter.split}".replace(".", "_")
    retriever = ChromaRetriever(collection=collection)
    retriever.add(docs)
    questions_by_text = {q["question"]: q for q in questions}
    n_unans = sum(1 for q in questions if not q.get("answerable", True))
    print(
        f"[runner] dataset={adapter.name} split={adapter.split}: loaded {len(docs)} chunks, "
        f"{len(questions)} questions ({n_unans} out-of-corpus) into Chroma"
    )

    inner_llm = _build_llm(provider, model)
    tracing_llm = TracingLLM(inner_llm)

    # --- baseline (grounded by default, or naive for the ablation) ---
    baseline_cls = NaiveRAG if naive_baseline else BaselineRAG
    baseline_pipeline = baseline_cls(retriever=retriever, llm=tracing_llm, k=5)
    print(f"[runner] running baseline ({baseline_cls.__name__}) ...")
    baseline_results = run_pipeline(
        "baseline", baseline_pipeline.ask, questions, tracing_llm, retriever
    )

    robustness = robustness_check or adapter.split == "adversarial"
    threshold = None if always_critique or robustness else confidence_threshold
    loop = RagLoop(
        Deps(
            retriever=retriever,
            llm=tracing_llm,
            k=5,
            confidence_threshold=threshold,
            robustness_check=robustness,
        ),
        max_attempts=2,
    )
    print(
        f"[runner] running ragloop "
        f"(gate={threshold!r} robustness={robustness}) ..."
    )
    ragloop_results = run_pipeline(
        "ragloop", loop.ask, questions, tracing_llm, retriever
    )

    print("[runner] scoring citation accuracy ...")
    _score_citation_accuracy(baseline_results)
    _score_citation_accuracy(ragloop_results)

    if judge:
        print("[runner] scoring with ragas (LLM judge) ...")
        _score_with_ragas(baseline_results)
        _score_with_ragas(ragloop_results)
        print("[runner] scoring with deepeval ...")
        _score_with_deepeval(baseline_results)
        _score_with_deepeval(ragloop_results)

    base_dicts = [dataclasses.asdict(r) for r in baseline_results]
    rag_dicts = [dataclasses.asdict(r) for r in ragloop_results]
    print("[runner] scoring deterministic metrics (recall@k, decline, similarity) ...")
    score_deterministic(base_dicts, questions_by_text)
    score_deterministic(rag_dicts, questions_by_text)

    return {
        "dataset": adapter.name,
        "split": adapter.split,
        "n_docs": len(docs),
        "n_questions": len(questions),
        "baseline": base_dicts,
        "ragloop": rag_dicts,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    from . import report  # local import avoids any circular-import risk

    parser = argparse.ArgumentParser(description="Run ragloop evals")
    parser.add_argument(
        "--llm",
        choices=["auto", "anthropic", "ollama", "offline"],
        default="auto",
        help="Which LLM to generate answers with. 'auto' uses Anthropic if "
        "ANTHROPIC_API_KEY is set, else offline. 'ollama' runs locally for $0.",
    )
    parser.add_argument("--model", default=None, help="Override the model id for the chosen provider.")
    parser.add_argument(
        "--offline", action="store_true", help="Alias for --llm offline (no API key, no cost)."
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also run the LLM-judged RAGAS/deepeval metrics (needs OPENAI/ANTHROPIC key; costs money).",
    )
    parser.add_argument(
        "--scenario",
        choices=["standard", "hard"],
        default=None,
        help="'standard' = bundled clean corpus; 'hard' = distractors + trap questions. "
        "Deprecated alias for --dataset bundled|hard.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Eval adapter: bundled, hard, hotpotqa, 2wiki, rgb, popqa, poisoned. "
        "Default: bundled (or --scenario).",
    )
    parser.add_argument("--limit", type=int, default=50, help="Cap HuggingFace datasets at N questions.")
    parser.add_argument(
        "--noise-ratio",
        type=float,
        default=0.8,
        help="RGB adapter: fraction of the index that is distractor noise (default 0.8).",
    )
    parser.add_argument("--poisoned-n", type=int, default=5, help="PoisonedRAG: poisoned docs per question.")
    parser.add_argument(
        "--bucket",
        choices=["head", "torso", "tail"],
        default=None,
        help="PopQA: keep only this popularity bucket.",
    )
    parser.add_argument(
        "--always-critique",
        action="store_true",
        help="Disable confidence gating (always run the grounded critic). Ablation vs gated loop.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Skip critique/re-loop when retrieval confidence >= this (ignored with --always-critique).",
    )
    parser.add_argument(
        "--robustness-check",
        action="store_true",
        help="Enable conflict detection in the critic (on automatically for --dataset poisoned).",
    )
    parser.add_argument(
        "--naive-baseline",
        action="store_true",
        help="Compare against a NAIVE RAG baseline (no grounding prompt) instead "
        "of the careful grounded one -- the honest ablation for the critic's value.",
    )
    args = parser.parse_args()
    provider = "offline" if args.offline else args.llm
    dataset_name = args.dataset
    if not dataset_name:
        dataset_name = "hard" if args.scenario == "hard" else "bundled"

    bundle = run_eval(
        dataset_name,
        provider=provider,
        model=args.model,
        judge=args.judge,
        always_critique=args.always_critique,
        confidence_threshold=args.confidence_threshold,
        robustness_check=args.robustness_check,
        naive_baseline=args.naive_baseline,
        limit=args.limit,
        noise_ratio=args.noise_ratio,
        poisoned_n=args.poisoned_n,
        bucket=args.bucket,
    )
    base_dicts = bundle["baseline"]
    rag_dicts = bundle["ragloop"]

    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(base_dicts + rag_dicts, indent=2))
    print(f"[runner] results written to {out_path}")
    report.print_table(base_dicts, rag_dicts)


if __name__ == "__main__":
    main()
