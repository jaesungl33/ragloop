"""Bundled Northstar policy corpora (clean + hard). Offline, no download."""
from __future__ import annotations

from ragloop import Document

from ..corpus import DOCS, QUESTIONS
from ..hard import HARD_DOCS, HARD_QUESTIONS
from .base import DatasetAdapter


class BundledAdapter(DatasetAdapter):
    name = "bundled"
    split = "clean"

    def documents(self) -> list[Document]:
        return list(DOCS)

    def questions(self) -> list[dict]:
        return list(QUESTIONS)


class HardAdapter(DatasetAdapter):
    name = "hard"
    split = "hard"

    def documents(self) -> list[Document]:
        return list(HARD_DOCS)

    def questions(self) -> list[dict]:
        return list(HARD_QUESTIONS)
