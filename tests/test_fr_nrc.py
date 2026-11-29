# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.fr_nrc, on a tiny synthetic French lexicon."""
import numpy as np
import pandas as pd
import pytest

from hparis.fr_nrc import FrenchNRCScorer, tokenize


@pytest.fixture
def scorer() -> FrenchNRCScorer:
    """Scorer on five synthetic entries (one multi-word, one false friend)."""
    entries = pd.DataFrame({
        "french": ["joie", "honte", "colère", "mise en garde", "est"],
        "valence": [0.9, 0.1, 0.2, 0.3, 0.6],
        "arousal": [0.7, 0.6, 0.9, 0.5, 0.4],
    })
    return FrenchNRCScorer(entries=entries, min_hits=1)


def test_tokenize_drops_elisions_and_keeps_accents():
    """Elided prefixes are removed and accented letters kept."""
    assert tokenize("L'honte d'une colère, qu'il soit") == ["honte", "une", "colère", "il", "soit"]


def test_stopword_false_friend_is_ignored_for_valence(scorer):
    """'est' (machine translation of 'east') must not count in valence."""
    out = scorer.score(pd.Series(["est est joie"]))
    assert out.loc[0, "valence"] == pytest.approx(0.9)
    assert out.loc[0, "hits_valence"] == 1


def test_multiword_and_stem_fallback(scorer):
    """Multi-word entries match first; inflected forms match through the stem."""
    out = scorer.score(pd.Series(["une mise en garde", "des joies et des hontes"]))
    assert out.loc[0, "valence"] == pytest.approx(0.3)
    assert out.loc[1, "valence"] == pytest.approx(np.mean([0.9, 0.1]))


def test_min_hits_gives_nan(scorer):
    """Below min_hits matches the score is NaN, so the ensemble ignores it."""
    scorer.min_hits = 2
    out = scorer.score(pd.Series(["joie", ""]))
    assert out[["valence", "arousal"]].isna().all().all()
