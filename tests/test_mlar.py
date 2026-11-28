# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.mlar, including a synthetic check that the factor is recovered."""
import numpy as np
import pandas as pd
import pytest

from hparis.mlar import (
    combine,
    factor_weights,
    fit_weights,
    seed_direction,
    seed_presence,
    triad_loadings,
)


def synthetic(n=60_000, loadings=(0.9, 0.5, 0.3), seed=0):
    """Known latent z and 3 views with independent errors; one language, varied lengths."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    views = {}
    for axis in "VA":
        for j, lam in enumerate(loadings, start=1):
            views[f"F{j}_{axis}"] = lam * z + np.sqrt(1 - lam**2) * rng.normal(size=n)
    return z, pd.DataFrame(views), pd.Series(rng.normal(3, 1, n)), pd.Series(["en"] * n)


def test_triad_recovers_known_loadings_and_rejects_bad_signs():
    lam = triad_loadings(0.9 * 0.5, 0.9 * 0.3, 0.5 * 0.3)
    assert lam == pytest.approx([0.9, 0.5, 0.3])
    assert triad_loadings(0.4, 0.2, -0.05) is None
    assert factor_weights(np.array([0.9, 0.5, 0.3])).sum() == pytest.approx(1.0)


def test_fit_and_combine_beat_the_best_single_view():
    z, views, log_words, lang = synthetic()
    fit = fit_weights(views, log_words, lang)
    assert fit[("V", "en")]["loadings"] == pytest.approx([0.9, 0.5, 0.3], abs=0.03)
    out = combine(views, lang, fit)
    best_single = np.corrcoef(views["F1_V"], z)[0, 1]
    assert np.corrcoef(out.iloc[:, 0], z)[0, 1] > best_single
    # the combined score keeps F1's scale
    assert out.iloc[:, 0].std(ddof=0) == pytest.approx(views["F1_V"].std(ddof=0))


def test_combine_keeps_f1_when_no_factor():
    _, views, log_words, lang = synthetic()
    views["F3_A"] = -views["F3_A"]  # inconsistent sign: no common factor for arousal
    fit = fit_weights(views, log_words, lang)
    assert fit[("A", "en")]["weights"] is None
    out = combine(views, lang, fit)
    assert np.allclose(out.iloc[:, 1], views["F1_A"])


def test_seed_direction_points_from_negative_to_positive():
    texts = pd.Series(["good day", "great news", "bad day", "awful news", "plain text"])
    z = np.array([[1.0, 0.0], [0.8, 0.1], [-1.0, 0.0], [-0.9, -0.1], [0.0, 0.0]])
    assert seed_presence(texts, "good great").tolist() == [True, True, False, False, False]
    d = seed_direction(z, texts, "good great", "bad awful")
    assert d[0] > 0.99
