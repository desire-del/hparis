# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for hparis.intensity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis.intensity import IntensityScorer, sentence_intensity_matrix


def test_sentence_intensity_matrix_extracts_cues():
    """Intensifiers, negation, exclamations, uppercase, repetitions and valence distance."""
    val_norm = {"great": 0.9, "awful": 0.1, "table": 0.5}
    sents = pd.Series([
        "The table is on the floor.",
        "VERY AWFUL! No, no, VERY great!!",
    ])
    mat = sentence_intensity_matrix(sents, val_norm)
    assert mat.shape == (2, 7)
    # Second sentence has more intensifiers, negations, exclamations, caps, repetitions, |V-0.5|
    assert (mat[1] >= mat[0]).all()
    assert mat[1, 2] > 0.0  # exclamation
    assert mat[1, 3] > 0.0  # uppercase


def test_intensity_scorer_fit_predict_and_roundtrip(tmp_path):
    """IntensityScorer learns arousal from synthetic sentences and aggregates per speech."""
    val_norm = {"calm": 0.5, "furious": 0.1, "joy": 0.9}
    sents = pd.Series(
        ["A calm statement."] * 25 + ["VERY FURIOUS! NOT acceptable!!"] * 25
    )
    arousal = np.array([0.2] * 25 + [0.8] * 25)
    scorer = IntensityScorer(val_norm=val_norm).fit(sents, arousal)
    speeches = pd.Series([
        "A calm statement. A calm statement.",
        "VERY FURIOUS! NOT acceptable!!",
    ])
    preds = scorer.predict_texts(speeches)
    assert preds.iloc[1] > preds.iloc[0]

    path = tmp_path / "intensity.joblib"
    scorer.save(path)
    loaded = IntensityScorer.load(path)
    assert np.allclose(loaded.predict_texts(speeches), preds)
