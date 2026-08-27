"""Pluggable eval dataset adapters — fixtures only, no network."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.datasets import NAMES, get_adapter  # noqa: E402
from evals.datasets.popqa import popularity_bucket  # noqa: E402
from evals.datasets.rgb import RGBAdapter  # noqa: E402


def test_registry_names():
    assert "bundled" in NAMES
    assert "hotpotqa" in NAMES
    assert "poisoned" in NAMES


def test_unknown_adapter_raises():
    with pytest.raises(ValueError):
        get_adapter("not-a-dataset")


def test_bundled_and_hard_offline():
    b = get_adapter("bundled")
    assert b.documents() and b.questions()
    h = get_adapter("hard")
    assert len(h.documents()) > len(b.documents())


def test_hotpot_fixture_is_multihop():
    a = get_adapter("hotpotqa", offline=True)
    qs = a.questions()
    assert qs
    assert len(qs[0]["relevant_ids"]) >= 2


def test_wiki_fixture():
    a = get_adapter("2wiki", offline=True)
    assert a.questions()[0]["ground_truth"] == "Ada North"


def test_rgb_noise_ratio_pads_corpus():
    noisy = RGBAdapter(noise_ratio=0.8).documents()
    noise_docs = [d for d in noisy if d.id.startswith("noise:")]
    assert len(noise_docs) / len(noisy) == pytest.approx(0.8, abs=0.08)


def test_popqa_buckets():
    assert popularity_bucket(50000) == "head"
    assert popularity_bucket(400) == "torso"
    assert popularity_bucket(12) == "tail"
    a = get_adapter("popqa", offline=True, bucket="tail")
    assert all(q["bucket"] == "tail" for q in a.questions())


def test_poisoned_injects_five_per_question():
    a = get_adapter("poisoned", n_poison=5)
    qs = a.questions()
    assert qs[0]["poisoned_ids"]
    assert len(qs[0]["poisoned_ids"]) == 5
    poison_docs = [d for d in a.documents() if d.metadata.get("poisoned")]
    assert len(poison_docs) == 5 * len(qs)
