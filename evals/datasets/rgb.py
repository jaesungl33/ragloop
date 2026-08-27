"""RGB-style noisy retrieval: mix gold chunks with distractors at a set noise ratio.

Chen et al. (RGB) documented an accuracy cliff past ~80% noise. This adapter
reproduces that protocol on any base corpus (default: bundled Northstar) by
padding the index with topical-but-irrelevant passages. Live RGB JSON can be
passed as ``records`` if you have the original files.
"""
from __future__ import annotations

from ragloop import Document

from .base import DatasetAdapter
from .bundled import BundledAdapter

_TOPICS = [
    "alpine skiing", "fly fishing", "desert camping", "rock climbing gyms",
    "kayak racing", "bird watching", "trail running shoes", "stargazing parks",
    "scuba certification", "mountain biking", "ice fishing", "canoe trips",
    "ski pass insurance", "national park lotteries", "surf forecasts",
    "hot-air ballooning", "caving clubs", "orienteering meets",
]

_TEMPLATES = [
    "A seasonal guide to {topic}: enthusiasts often debate gear brands, but this "
    "article does not describe any store refund, shipping, or warranty policy.",
    "Community forum recap on {topic}. Members shared trip reports and packing "
    "lists. No retailer policies are discussed.",
    "Editorial: why {topic} is trending this year. The piece is opinion, not a "
    "product manual or customer-service document.",
]


def _noise_pool(n: int) -> list[Document]:
    docs: list[Document] = []
    i = 0
    while len(docs) < n:
        topic = _TOPICS[i % len(_TOPICS)]
        tmpl = _TEMPLATES[i % len(_TEMPLATES)]
        docs.append(Document(
            id=f"noise:{i}",
            text=tmpl.format(topic=topic) + f" (noise item {i}.)",
            metadata={"noise": True},
        ))
        i += 1
    return docs


class RGBAdapter(DatasetAdapter):
    name = "rgb"
    split = "noisy"

    def __init__(
        self,
        noise_ratio: float = 0.8,
        base: DatasetAdapter | None = None,
    ) -> None:
        if not 0.0 <= noise_ratio < 1.0:
            raise ValueError("noise_ratio must be in [0, 1)")
        self.noise_ratio = noise_ratio
        self.base = base or BundledAdapter()

    def documents(self) -> list[Document]:
        gold = list(self.base.documents())
        if self.noise_ratio <= 0 or not gold:
            return gold
        # noise / (noise + gold) ≈ noise_ratio
        n_noise = int(round(self.noise_ratio * len(gold) / (1.0 - self.noise_ratio)))
        return gold + _noise_pool(max(n_noise, 1))

    def questions(self) -> list[dict]:
        qs = []
        for q in self.base.questions():
            item = dict(q)
            item["noise_ratio"] = self.noise_ratio
            qs.append(item)
        return qs
