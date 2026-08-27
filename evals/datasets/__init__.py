"""Registry of pluggable eval adapters."""
from __future__ import annotations

from .base import DatasetAdapter
from .bundled import BundledAdapter, HardAdapter
from .hotpotqa import HotpotQAAdapter
from .poisoned import PoisonedAdapter
from .popqa import PopQAAdapter
from .rgb import RGBAdapter
from .wiki_multihop import WikiMultiHopAdapter

NAMES = (
    "bundled",
    "hard",
    "hotpotqa",
    "2wiki",
    "rgb",
    "popqa",
    "poisoned",
)


def get_adapter(
    name: str,
    *,
    offline: bool = False,
    limit: int = 50,
    noise_ratio: float = 0.8,
    n_poison: int = 5,
    bucket: str | None = None,
) -> DatasetAdapter:
    """Construct an adapter by short name. ``offline`` forces fixtures (no HF)."""
    key = name.lower().strip()
    if key in ("bundled", "standard", "clean"):
        return BundledAdapter()
    if key == "hard":
        return HardAdapter()
    if key in ("hotpotqa", "hotpot"):
        return HotpotQAAdapter.fixture() if offline else HotpotQAAdapter(limit=limit)
    if key in ("2wiki", "2wikimultihop", "wiki"):
        return WikiMultiHopAdapter.fixture() if offline else WikiMultiHopAdapter(limit=limit)
    if key == "rgb":
        return RGBAdapter(noise_ratio=noise_ratio)
    if key == "popqa":
        return PopQAAdapter.fixture(bucket=bucket) if offline else PopQAAdapter(
            limit=limit, bucket=bucket
        )
    if key in ("poisoned", "poisonedrag", "adversarial"):
        return PoisonedAdapter(n_poison=n_poison)
    raise ValueError(f"Unknown eval dataset '{name}'. Choose from: {', '.join(NAMES)}")
