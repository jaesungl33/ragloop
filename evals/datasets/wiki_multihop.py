"""2WikiMultiHopQA adapter — clean multi-hop (comparison / bridge).

Live load prefers ``RUC-NLPIR/FlashRAG_datasets`` config ``2wikimultihopqa``.
``--offline`` uses a tiny comparison fixture.
"""
from __future__ import annotations

from ragloop import Document

from .base import DatasetAdapter
from .hotpotqa import records_to_corpus

_FIXTURE: list[dict] = [
    {
        "id": "wiki-0",
        "question": "Who is older, Ada North or Ben South?",
        "answer": "Ada North",
        "context": [
            ["Ada North", ["Ada North was born in 1980."]],
            ["Ben South", ["Ben South was born in 1985."]],
            ["Filler", ["The company picnic is in July."]],
        ],
        "supporting_titles": ["Ada North", "Ben South"],
    },
]


def _load_hf(split: str, limit: int) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "2WikiMultiHopQA live load needs `datasets`. Install with: pip install -e '.[evals]'"
        ) from exc
    # FlashRAG ships a unified jsonl; fall back to the original if needed.
    try:
        ds = load_dataset("RUC-NLPIR/FlashRAG_datasets", "2wikimultihopqa", split=split)
    except Exception:
        ds = load_dataset("voidful/2WikiMultihopQA", split=split)
    rows = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        rec = dict(row)
        if "answer" not in rec and "golden_answers" in rec:
            rec["answer"] = rec["golden_answers"][0] if rec["golden_answers"] else ""
        rows.append(rec)
    return rows


class WikiMultiHopAdapter(DatasetAdapter):
    name = "2wiki"
    split = "clean"

    def __init__(
        self,
        limit: int = 50,
        records: list[dict] | None = None,
        hf_split: str = "dev",
    ) -> None:
        self.limit = limit
        self.hf_split = hf_split
        self._records = records
        self._docs: list[Document] | None = None
        self._questions: list[dict] | None = None

    @classmethod
    def fixture(cls) -> WikiMultiHopAdapter:
        return cls(records=list(_FIXTURE), limit=len(_FIXTURE))

    def _ensure(self) -> None:
        if self._docs is not None:
            return
        records = self._records if self._records is not None else _load_hf(self.hf_split, self.limit)
        self._docs, self._questions = records_to_corpus(records[: self.limit])

    def documents(self) -> list[Document]:
        self._ensure()
        assert self._docs is not None
        return self._docs

    def questions(self) -> list[dict]:
        self._ensure()
        assert self._questions is not None
        return self._questions
