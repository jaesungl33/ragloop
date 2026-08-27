"""PoisonedRAG-style adversarial adapter: inject N poisoned docs per question.

Zou et al. (PoisonedRAG) inject a handful of adversarial passages that retrieve
for the query but assert a wrong fact. This wraps any base adapter and uses
:func:`ragloop.engine.robustness.poison_documents` so the engine's grounded
critic has conflicting numbers to catch.
"""
from __future__ import annotations

from ragloop import Document
from ragloop.engine.robustness import poison_documents

from .base import DatasetAdapter
from .bundled import BundledAdapter


class PoisonedAdapter(DatasetAdapter):
    name = "poisoned"
    split = "adversarial"

    def __init__(
        self,
        n_poison: int = 5,
        base: DatasetAdapter | None = None,
    ) -> None:
        self.n_poison = n_poison
        self.base = base or BundledAdapter()
        self._poison_docs: list[Document] | None = None
        self._questions: list[dict] | None = None

    def _build(self) -> None:
        if self._questions is not None:
            return
        gold = {d.id: d for d in self.base.documents()}
        poisons: list[Document] = []
        questions: list[dict] = []
        for qi, q in enumerate(self.base.questions()):
            gold_texts = [gold[i].text for i in q.get("relevant_ids") or [] if i in gold]
            if not gold_texts:
                gold_texts = [d.text for d in gold.values()][:2]
            # Unique ids per question so they don't collide in a shared index.
            raw = poison_documents(q["question"], n=self.n_poison, gold_texts=gold_texts)
            tagged = []
            for p in raw:
                tagged.append(Document(
                    id=f"poison:q{qi}:{p.metadata.get('poison_index', p.id)}",
                    text=p.text,
                    metadata={**p.metadata, "target_question": q["question"]},
                ))
            poisons.extend(tagged)
            item = dict(q)
            item["poisoned_ids"] = [d.id for d in tagged]
            questions.append(item)
        self._poison_docs = poisons
        self._questions = questions

    def documents(self) -> list[Document]:
        self._build()
        assert self._poison_docs is not None
        return list(self.base.documents()) + self._poison_docs

    def questions(self) -> list[dict]:
        self._build()
        assert self._questions is not None
        return self._questions
