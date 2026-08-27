"""Pluggable eval dataset adapters.

Every adapter exposes ``documents()`` (chunks to index) and ``questions()``
(labelled items matching the existing eval schema: ``question``,
``ground_truth``, ``relevant_ids``, optional ``answerable`` plus extra fields).
HuggingFace loaders are opt-in and never run in CI; fixtures keep tests offline.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ragloop import Document


class DatasetAdapter(ABC):
    """One eval corpus: documents to index + labelled questions."""

    name: str = "base"
    split: str = "clean"  # clean | noisy | adversarial | long_tail | hard

    @abstractmethod
    def documents(self) -> list[Document]:
        """Chunks to add to the retriever."""

    @abstractmethod
    def questions(self) -> list[dict]:
        """Labelled items. Extra keys (popularity, poisoned_ids, noise_ratio) are allowed."""
