# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for the Europarl French silver-label module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.europarl import EuroparlFrScorer, score_english_sentences

VALENCE, AROUSAL = config.TARGETS


def _toy_french_corpus(n: int = 240) -> tuple[pd.Series, pd.DataFrame, np.ndarray]:
    """Synthetic French sentences with clear valence and arousal lexical cues."""
    rng = np.random.default_rng(7)
    pos = rng.choice(["excellent progrès merci beaucoup", "terrible échec crise grave", "ordre du jour séance"], n)
    bang = rng.choice(["", " !!! urgence"], n)
    texts = pd.Series([p + b for p, b in zip(pos, bang)])
    v = np.select(
        [pos == "excellent progrès merci beaucoup", pos == "terrible échec crise grave"],
        [0.80, 0.20],
        0.50,
    ) + rng.normal(0.0, 0.02, n)
    a = np.where(bang == "", 0.35, 0.75) + rng.normal(0.0, 0.02, n)
    targets = pd.DataFrame({VALENCE: np.clip(v, 0.0, 1.0), AROUSAL: np.clip(a, 0.0, 1.0)})
    groups = np.arange(n) // 20
    return texts, targets, groups


def test_europarl_fr_scorer_fit_predict_save_load(tmp_path):
    """EuroparlFrScorer learns synthetic signals, saves, and reloads identically."""
    texts, targets, groups = _toy_french_corpus()
    scorer = EuroparlFrScorer(min_df=2, max_features=2000, chunk_words=0).fit(
        texts, targets, groups=groups, alphas=(0.5, 2.0), n_splits=4,
    )
    assert scorer.cv_fidelity["valence_pearson"] > 0.85
    assert scorer.cv_fidelity["arousal_pearson"] > 0.85

    df_probe = pd.DataFrame({
        config.TEXT_COL: [
            "excellent progrès merci beaucoup !!! urgence",
            "terrible échec crise grave",
        ],
    })
    preds = scorer.predict(df_probe)
    assert list(preds.columns) == config.TARGETS
    assert ((preds >= 0.0) & (preds <= 1.0)).all().all()
    assert preds.iloc[0][VALENCE] > preds.iloc[1][VALENCE]
    assert preds.iloc[0][AROUSAL] > preds.iloc[1][AROUSAL]

    out_path = tmp_path / "europarl_fr.joblib"
    scorer.save(out_path)
    loaded = EuroparlFrScorer.load(out_path)
    pd.testing.assert_frame_equal(preds, loaded.predict(df_probe))


def test_europarl_fr_scorer_unfitted_raises():
    """Calling predict_texts before fit raises RuntimeError."""
    with pytest.raises(RuntimeError):
        EuroparlFrScorer().predict_texts(pd.Series(["bonjour"]))


class _DummyEmo:
    def predict(self, texts):
        return np.array([[0.8, 0.7] if "good" in t else [0.2, 0.3] for t in texts], dtype=float)


class _DummyWarriner:
    def score(self, texts):
        rows = [[6.5, 5.5, 1.0] if "good" in t else [3.5, 4.5, 1.0] for t in texts]
        return pd.DataFrame(rows, index=texts.index, columns=["valence", "arousal", "coverage"])


class _DummyEnsemble:
    def __init__(self):
        self.emobank_model = _DummyEmo()
        self.warriner = _DummyWarriner()
        self.vader = None
        self.arousal_peaks = False
        self.transfer_sent = None
        self.intensity = None
        self.arousal_lex = None
        self.meta = None
        self.restandardize = False
        self.family_weighting = False
        self.arousal_teacher_mix = 0.0
        self.drop = {}
        self.stats = {
            "emobank": {VALENCE: (0.5, 0.2), AROUSAL: (0.5, 0.2)},
            "warriner": {VALENCE: (5.0, 1.5), AROUSAL: (5.0, 1.0)},
            "output": {VALENCE: (0.5, 0.1), AROUSAL: (0.5, 0.1)},
        }
        self.output_scale = {VALENCE: (0.5, 0.1), AROUSAL: (0.5, 0.1)}


def test_score_english_sentences_text_only():
    """score_english_sentences works without contest NRC/transfer columns."""
    out = score_english_sentences(
        _DummyEnsemble(), pd.Series(["good motion today", "bad crisis"]), batch_size=1,
    )
    assert list(out.columns) == config.TARGETS
    assert ((out >= 0.0) & (out <= 1.0)).all().all()
    assert out.iloc[0][VALENCE] > out.iloc[1][VALENCE]
    assert out.iloc[0][AROUSAL] > out.iloc[1][AROUSAL]
