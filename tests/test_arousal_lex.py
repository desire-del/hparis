# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.arousal_lex`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis.arousal_lex import ArousalLexScorer, score_lexicon_sentences


def test_score_lexicon_sentences_length_weighted_and_fallback():
    """Sentence-level scoring weights by sentence length and falls back on OOV texts."""
    lex = {"calm": 0.1, "furious": 0.9}
    texts = pd.Series([
        "A calm day. Furious!",  # 3 words @ 0.1 + 1 word @ 0.9 => (0.3 + 0.9) / 4 = 0.3
        "Unknown tokens only.",   # fallback to prior mean (0.5)
    ])
    scores = score_lexicon_sentences(texts, lex)
    assert scores.iloc[0] == pytest.approx(0.3)
    assert scores.iloc[1] == pytest.approx(0.5)


def test_arousal_lex_scorer_roundtrip(tmp_path):
    """ArousalLexScorer scores both axes and round-trips without external files."""
    scorer = ArousalLexScorer(
        glasgow={"calm": 0.2, "rage": 0.9},
        nrc_ail={"calm": 0.1, "rage": 0.85},
    )
    texts = pd.Series(["Calm speech.", "Rage and fury!"])
    df = scorer.score(texts)
    assert list(df.columns) == ["glasgow", "nrc_ail"]
    assert df.loc[1, "glasgow"] > df.loc[0, "glasgow"]
    assert df.loc[1, "nrc_ail"] > df.loc[0, "nrc_ail"]

    path = tmp_path / "arousal_lex.joblib"
    scorer.save(path)
    loaded = ArousalLexScorer.load(path)
    assert np.allclose(loaded.score(texts).to_numpy(), df.to_numpy())
