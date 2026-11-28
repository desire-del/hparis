# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
import numpy as np
import pandas as pd
import pytest

from hparis.affect import blend, bridge_columns, chunk_scores, shrink_spread, to_scale


class WordCount:
    """Fake teacher: output 1 = number of words, output 2 = 1 if '!' else 0."""

    def predict(self, texts: pd.Series) -> np.ndarray:
        return np.column_stack([texts.str.split().str.len(), texts.str.contains("!")])


def test_chunk_scores_word_weighted_mean():
    out = chunk_scores(WordCount(), pd.Series(["One two three. Four!", "", "Alone"]))
    # sentences of 3 and 1 words: (3*3 + 1*1) / 4 ; '!' only in the 1-word sentence: 1/4
    assert out[0] == pytest.approx([2.5, 0.25])
    assert out[1, 1] == 0 and out[2, 0] == 1


def test_bridge_columns_keep_translation_families():
    cols = ["nrc_V_mean", "glove_mean_03", "en_hedging_density", "ctx_emotional_run_max",
            "log_n_words", "native_negations_density", "clean_text"]
    assert bridge_columns(cols) == cols[:4]


def test_shrink_spread_and_to_scale():
    x = np.random.default_rng(0).normal(3, 2, 1000)
    s = shrink_spread(x, reference_std=0.5, reliability=0.8)
    assert s.mean() == pytest.approx(x.mean()) and s.std() == pytest.approx(0.4)
    t = to_scale(x, 0.49, 0.083)
    assert t.mean() == pytest.approx(0.49) and t.std() == pytest.approx(0.083)
    assert np.corrcoef(x, t)[0, 1] == pytest.approx(1)


def test_blend_matches_theory():
    rng = np.random.default_rng(1)
    n = 200_000
    y = rng.standard_normal(n)
    a = 0.47 * y + np.sqrt(1 - 0.47 ** 2) * rng.standard_normal(n)
    b = 0.40 * y + np.sqrt(1 - 0.40 ** 2) * rng.standard_normal(n)
    z, info = blend([a, b], [0.47, 0.40])
    assert info["expected_rho"] > 0.47
    assert np.corrcoef(z, y)[0, 1] == pytest.approx(info["expected_rho"], abs=0.01)
    with pytest.raises(ValueError):
        blend([a, b])
