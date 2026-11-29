# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the language-aware valence blend (hparis.blend_rule)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis import config
from hparis.blend_rule import blend_by_language, build_submission, language_of

V, A = config.TARGETS


def _frame(n: int = 200, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Two noisy predictors of one latent valence, half English and half French."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    scores = pd.DataFrame({"ensemble": latent + rng.normal(scale=0.5, size=n),
                           "mimic": 3.0 + 2.0 * latent + rng.normal(scale=1.0, size=n)})
    source = pd.Series(["uk_commons", "assemblee"] * (n // 2))
    return scores, source


def test_language_of():
    src = pd.Series(["uk_commons", "us_congress", "assemblee", "senat", "italy"])
    assert language_of(src).tolist() == ["en", "en", "fr", "fr", "other"]


def test_blend_equalises_languages_and_scale():
    scores, source = _frame()
    scores.loc[source == "assemblee"] += 10.0  # a language-level shift must disappear
    out = blend_by_language(scores, language_of(source), scale=(0.5, 0.09))
    by_lang = out.groupby(language_of(source))
    assert np.allclose(by_lang.mean(), 0.5, atol=1e-9)
    assert np.allclose(by_lang.std(), 0.09, atol=1e-9)
    assert out.between(0, 1).all()


def test_french_weights_favour_ensemble():
    scores, source = _frame()
    lang = language_of(source)
    out = blend_by_language(scores, lang)
    fr = lang == "fr"
    r_ens = np.corrcoef(out[fr], scores.loc[fr, "ensemble"])[0, 1]
    r_equal = np.corrcoef(blend_by_language(scores, lang, weights={})[fr],
                          scores.loc[fr, "ensemble"])[0, 1]
    assert r_ens > r_equal


def test_build_submission_layout():
    scores, source = _frame(10)
    ids = pd.Index(range(100, 110), name=config.ID_COL)
    ens = pd.DataFrame({V: scores["ensemble"].to_numpy(), A: 0.0}, index=ids)
    mim = pd.DataFrame({V: scores["mimic"].to_numpy(), A: 0.0}, index=ids)
    aro = pd.DataFrame({V: 0.0, A: np.linspace(0.4, 0.6, 10)}, index=ids[::-1])
    out = build_submission(ens, mim, aro, pd.Series(source.to_numpy(), index=ids))
    assert out.columns.tolist() == [config.ID_COL, V, A]
    assert out[config.ID_COL].tolist() == list(ids[::-1])
    assert np.allclose(out[A], aro[A])
