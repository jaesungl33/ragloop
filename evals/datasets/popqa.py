"""PopQA adapter — popularity-graded long-tail factual questions.

Mallen et al. (PopQA) slice questions by subject popularity. Live load tries
``RUC-NLPIR/FlashRAG_datasets`` config ``popqa``. Fixtures cover head / torso /
tail so tests can assert bucketing without a download.
"""
from __future__ import annotations

from ragloop import Document

from .base import DatasetAdapter

_FIXTURE: list[dict] = [
    {
        "question": "What is the capital of France?",
        "answer": "Paris",
        "s_pop": 50000,
        "context": "France is a country in Europe. Its capital city is Paris.",
        "id": "pop-head",
    },
    {
        "question": "What is the capital of Maine?",
        "answer": "Augusta",
        "s_pop": 400,
        "context": "Maine is a U.S. state. Its capital is Augusta.",
        "id": "pop-torso",
    },
    {
        "question": "Who founded Northstar Outdoors?",
        "answer": "The sources do not name a founder.",
        "s_pop": 12,
        "context": "Northstar Outdoors ships outdoor gear from Portland, Maine.",
        "id": "pop-tail",
        "answerable": False,
    },
]


def popularity_bucket(pop: float) -> str:
    """head / torso / tail by subject popularity (s_pop)."""
    if pop >= 1000:
        return "head"
    if pop >= 100:
        return "torso"
    return "tail"


def _row_pop(row: dict) -> float:
    for key in ("s_pop", "pop", "popularity", "subj_pop"):
        if row.get(key) is not None:
            try:
                return float(row[key])
            except (TypeError, ValueError):
                continue
    return 0.0


def _load_hf(split: str, limit: int) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "PopQA live load needs `datasets`. Install with: pip install -e '.[evals]'"
        ) from exc
    try:
        ds = load_dataset("RUC-NLPIR/FlashRAG_datasets", "popqa", split=split)
    except Exception:
        ds = load_dataset("akariasai/PopQA", split=split)
    rows = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        rows.append(dict(row))
    return rows


class PopQAAdapter(DatasetAdapter):
    name = "popqa"
    split = "long_tail"

    def __init__(
        self,
        limit: int = 50,
        records: list[dict] | None = None,
        hf_split: str = "test",
        bucket: str | None = None,
    ) -> None:
        self.limit = limit
        self.hf_split = hf_split
        self.bucket = bucket  # optional: keep only this popularity bucket
        self._records = records
        self._docs: list[Document] | None = None
        self._questions: list[dict] | None = None

    @classmethod
    def fixture(cls, bucket: str | None = None) -> PopQAAdapter:
        return cls(records=list(_FIXTURE), limit=len(_FIXTURE), bucket=bucket)

    def _ensure(self) -> None:
        if self._docs is not None:
            return
        records = self._records if self._records is not None else _load_hf(self.hf_split, self.limit)
        docs: list[Document] = []
        questions: list[dict] = []
        for rec in records:
            pop = _row_pop(rec)
            bkt = popularity_bucket(pop)
            if self.bucket and bkt != self.bucket:
                continue
            rid = str(rec.get("id") or rec.get("question", "")[:24])
            ctx = rec.get("context") or rec.get("text") or rec.get("s_wiki") or ""
            if isinstance(ctx, list):
                ctx = " ".join(str(x) for x in ctx)
            doc_id = f"popqa:{rid}"
            docs.append(Document(id=doc_id, text=str(ctx), metadata={"popularity": pop, "bucket": bkt}))
            ans = rec.get("answer") or rec.get("possible_answers") or rec.get("ground_truth") or ""
            if isinstance(ans, list):
                ans = ans[0] if ans else ""
            questions.append({
                "question": rec["question"],
                "ground_truth": str(ans),
                "relevant_ids": [doc_id] if ctx else [],
                "answerable": rec.get("answerable", bool(ctx)),
                "popularity": pop,
                "bucket": bkt,
            })
            if len(questions) >= self.limit:
                break
        self._docs, self._questions = docs, questions

    def documents(self) -> list[Document]:
        self._ensure()
        assert self._docs is not None
        return self._docs

    def questions(self) -> list[dict]:
        self._ensure()
        assert self._questions is not None
        return self._questions
