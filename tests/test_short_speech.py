# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for hparis.short_speech."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.short_speech import (
    apply_short_speech_adjustment,
    dedup_predictions,
    length_bins,
    word_counts,
)

VAL, ARO = config.TARGETS


def test_word_counts_and_length_bins() -> None:
    texts = pd.Series(["one", "one two three four five", " ".join(["w"] * 12), " ".join(["w"] * 30), " ".join(["w"] * 60)])
    nw = word_counts(texts)
    assert list(nw) == [1, 5, 12, 30, 60]
    assert list(length_bins(nw)) == ["1-4", "5-10", "11-25", "26-50", "51+"]


def test_dedup_predictions_averages_exact_copies() -> None:
    texts = pd.Series(["order", "order", "unique speech here"])
    scores = pd.DataFrame({VAL: [0.2, 0.6, 0.9], ARO: [0.4, 0.8, 0.1]})
    out = dedup_predictions(scores, texts)
    np.testing.assert_allclose(out[VAL].to_numpy(), [0.4, 0.4, 0.9])
    np.testing.assert_allclose(out[ARO].to_numpy(), [0.6, 0.6, 0.1])


def test_eb_cap_shrinks_only_overdispersed_bins() -> None:
    rng = np.random.default_rng(7)
    n_bin = 40
    # 1-4 words: noisy over-dispersed scores around source mean
    short_texts = [f"w{i}" for i in range(n_bin)]
    # 51+ words: well-calibrated scores with std ~ 0.05 < 1.25 * 0.06
    long_texts = [" ".join([f"word{j}" for j in range(55)]) for _ in range(n_bin)]
    df = pd.DataFrame({
        config.TEXT_COL: short_texts + long_texts,
        "source": (["assemblee", "uk_commons"] * (n_bin // 2)) * 2,
    })
    scores = pd.DataFrame({
        VAL: np.concatenate([0.5 + rng.normal(0.0, 0.18, n_bin), 0.5 + rng.normal(0.0, 0.05, n_bin)]).clip(0.0, 1.0),
        ARO: np.concatenate([0.5 + rng.normal(0.0, 0.18, n_bin), 0.5 + rng.normal(0.0, 0.05, n_bin)]).clip(0.0, 1.0),
    })
    scale = {VAL: (0.5, 0.06), ARO: (0.5, 0.06)}
    out = apply_short_speech_adjustment(
        scores, df, output_scale=scale, mode="eb_cap", dedup=False, cap_mult=1.25, cap_power=0.5,
    )
    assert out[ARO].iloc[:n_bin].std() < scores[ARO].iloc[:n_bin].std()
    np.testing.assert_allclose(out[ARO].iloc[n_bin:], scores[ARO].iloc[n_bin:])
    assert ((out >= 0.0) & (out <= 1.0)).all().all()


def test_disp_cap_and_invalid_mode() -> None:
    df = pd.DataFrame({config.TEXT_COL: [f"t{i}" for i in range(10)], "source": ["senat"] * 10})
    scores = pd.DataFrame({VAL: np.linspace(0.2, 0.8, 10), ARO: np.linspace(0.1, 0.9, 10)})
    scale = {VAL: (0.5, 0.08), ARO: (0.5, 0.06)}
    out = apply_short_speech_adjustment(
        scores, df, output_scale=scale, mode="disp_cap", dedup=True,
        cap_mult=1.0, bin_reliability={VAL: {"1-4": 0.5}, ARO: {"1-4": 0.25}},
    )
    assert out[ARO].std() < scores[ARO].std()
    with pytest.raises(ValueError, match="Unknown short_speech_mode"):
        apply_short_speech_adjustment(scores, df, mode="invalid_mode")
