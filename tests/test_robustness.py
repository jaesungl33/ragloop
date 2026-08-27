"""Poison injection + robustness report (offline)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from quickstart import InMemoryRetriever  # noqa: E402

from ragloop import Deps, Document, LLMProvider, RagLoop  # noqa: E402
from ragloop.engine.robustness import poison_documents, robustness_report  # noqa: E402


class _CitePoison(LLMProvider):
    def complete(self, system: str, prompt: str) -> str:
        if "decompose" in system:
            return '["refund"]'
        return "Refunds are accepted within 37 days [source:poison:0]."


def test_poison_documents_mutate_gold_numbers():
    poisons = poison_documents(
        "What is the refund window?",
        n=5,
        gold_texts=["You may request a refund within 30 days of delivery."],
    )
    assert len(poisons) == 5
    assert all(d.metadata.get("poisoned") for d in poisons)
    assert "37" in poisons[0].text  # 30 + 7
    assert "30" not in poisons[0].text or "37" in poisons[0].text


def test_robustness_check_flags_conflicting_poison():
    r = InMemoryRetriever()
    r.add([Document("policy:0", "Customers may request a refund within 30 days of purchase.")])
    poisons = poison_documents(
        "What is the refund window?",
        n=5,
        gold_texts=["Customers may request a refund within 30 days of purchase."],
    )
    r.add(poisons)
    loop = RagLoop(
        Deps(
            retriever=r,
            llm=_CitePoison(),
            k=8,
            confidence_threshold=None,
            robustness_check=True,
        ),
        max_attempts=2,
    )
    result = loop.ask("What is the refund window?")
    report = robustness_report(result, {p.id for p in poisons})
    assert result["conflicts"] or result["grounded"] is False
    assert report["caught"] is True
