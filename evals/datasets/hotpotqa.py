"""HotpotQA adapter — clean multi-hop.

Live load uses ``hotpotqa/hotpot_qa`` (distractor split). Tests and
``--offline`` use a tiny two-hop fixture so CI never hits the network.
"""
from __future__ import annotations

from ragloop import Document

from .base import DatasetAdapter

# Two-hop fixture: answer is in neither chunk alone.
_FIXTURE: list[dict] = [
    {
        "id": "fix-0",
        "question": "In what year was Northstar Outdoors founded?",
        "answer": "2014",
        "context": [
            ["River Bend Trail", ["The River Bend Trail in Maine was completed in 2014."]],
            ["Northstar Outdoors", [
                "Northstar Outdoors was founded the same year the River Bend Trail was completed."
            ]],
            ["Unrelated", ["Portland is known for its waterfront."]],
        ],
        "supporting_titles": ["River Bend Trail", "Northstar Outdoors"],
    },
]


def _paragraphs_from_context(context) -> list[tuple[str, str]]:
    """Normalize HotpotQA context (list-of-pairs or dict-of-lists) to (title, text)."""
    out: list[tuple[str, str]] = []
    if isinstance(context, dict):
        titles = context.get("title") or []
        sents = context.get("sentences") or []
        for title, sentences in zip(titles, sents, strict=False):
            out.append((str(title), " ".join(str(s) for s in sentences)))
        return out
    for item in context or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sentences = item[0], item[1]
            text = " ".join(str(s) for s in sentences) if isinstance(sentences, list) else str(sentences)
            out.append((str(title), text))
    return out


def records_to_corpus(records: list[dict]) -> tuple[list[Document], list[dict]]:
    docs: list[Document] = []
    questions: list[dict] = []
    seen: set[str] = set()
    for rec in records:
        relevant: list[str] = []
        supporting = set(rec.get("supporting_titles") or [])
        if not supporting:
            sf = rec.get("supporting_facts") or {}
            if isinstance(sf, dict):
                supporting = set(sf.get("title") or [])
            elif isinstance(sf, list):
                supporting = {str(x[0]) for x in sf if x}
        for i, (title, text) in enumerate(_paragraphs_from_context(rec.get("context"))):
            doc_id = f"{title}:{i}:{rec.get('id', 'x')}"
            if doc_id not in seen:
                docs.append(Document(id=doc_id, text=text, metadata={"title": title}))
                seen.add(doc_id)
            if not supporting or title in supporting:
                relevant.append(doc_id)
        questions.append({
            "question": rec["question"],
            "ground_truth": rec.get("answer") or rec.get("ground_truth", ""),
            "relevant_ids": relevant,
            "answerable": True,
        })
    return docs, questions


def _load_hf(split: str, limit: int) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "HotpotQA live load needs `datasets`. Install with: pip install -e '.[evals]'"
        ) from exc
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    rows = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        rows.append(dict(row))
    return rows


class HotpotQAAdapter(DatasetAdapter):
    name = "hotpotqa"
    split = "clean"

    def __init__(
        self,
        limit: int = 50,
        records: list[dict] | None = None,
        hf_split: str = "validation",
    ) -> None:
        self.limit = limit
        self.hf_split = hf_split
        self._records = records
        self._docs: list[Document] | None = None
        self._questions: list[dict] | None = None

    @classmethod
    def fixture(cls) -> HotpotQAAdapter:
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
