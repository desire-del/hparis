# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.annotation, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.annotation import assign, compare_to_humans, draw_items, icc1

VALENCE, AROUSAL = config.TARGETS


@pytest.fixture
def toy() -> pd.DataFrame:
    """400 fake speeches, 2 parliaments, text and length columns."""
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame({
        "id": np.arange(n),
        "clean_text": [f"speech {i}" for i in range(n)],
        "source": rng.choice(["senat", "uk_commons"], n),
        "log_n_words": rng.normal(4, 1, n),
    })


def test_annotation_design(toy):
    """Each item gets 2 distinct annotators and the workload is balanced."""
    items = draw_items(toy, n=60)
    assigned = assign(items, n_annotators=6)
    per_item = assigned.groupby("item").annotator.nunique()
    assert (per_item == 2).all() and len(items) == 60
    load = assigned.annotator.value_counts()
    assert load.max() - load.min() <= 2


def test_icc_and_comparison():
    """Perfect agreement gives ICC = 1; a perfectly ranked method gives Spearman = 1."""
    items = [f"T{i}" for i in range(10)]
    ratings = pd.DataFrame({
        "annotator": ["A1"] * 10 + ["A2"] * 10,
        "item": items * 2,
        "valence": list(range(1, 11)) * 2,
        "arousal": list(range(1, 11)) * 2,
    })
    assert icc1(ratings, "valence") == pytest.approx(1.0)
    human = pd.DataFrame({"id": range(10), "valence": range(10), "arousal": range(10)})
    scores = pd.DataFrame({
        "id": range(10),
        f"m:{VALENCE}": np.arange(10) * 0.1,
        f"m:{AROUSAL}": -np.arange(10),
    })
    result = compare_to_humans(human, scores).set_index("axis").spearman
    assert result["valence"] == pytest.approx(1.0) and result["arousal"] == pytest.approx(-1.0)
