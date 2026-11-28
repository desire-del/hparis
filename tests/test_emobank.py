# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for the EmoBank text model, on a synthetic corpus (CI has no dataset)."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.emobank import agreement_with_nrc, predict_targets, tune_and_evaluate


def _toy_emobank(n: int = 300) -> pd.DataFrame:
    """Sentences whose valence follows 'good'/'bad' words and arousal follows '!'."""
    rng = np.random.default_rng(0)
    words = rng.choice(["good great", "bad awful", "table chair"], n)
    bangs = rng.choice(["", " !!!"], n)
    valence = np.select([words == "good great", words == "bad awful"], [4.0, 2.0], 3.0)
    arousal = np.where(bangs == "", 2.5, 3.8)
    split = np.array(["train"] * (n - 100) + ["dev"] * 50 + ["test"] * 50)
    return pd.DataFrame({"text": [w + b for w, b in zip(words, bangs)], "V": valence,
                         "A": arousal + rng.normal(0, 0.05, n), "split": split})


def test_model_learns_valence_and_arousal():
    """A learnable toy signal gives a high held-out Spearman on both axes."""
    model, report = tune_and_evaluate(_toy_emobank())
    assert report["test_spearman"]["V"] > 0.8 and report["test_spearman"]["A"] > 0.6
    scores = predict_targets(model, pd.Series(["good great !!!", "bad awful"]))
    assert list(scores.columns) == config.TARGETS
    assert scores.iloc[0, 0] > scores.iloc[1, 0]


def test_agreement_table_has_one_row_per_parliament():
    """The NRC agreement table covers every parliament."""
    df = pd.DataFrame({"source": ["a"] * 5 + ["b"] * 5, "nrc_V_mean": np.arange(10.0),
                       "nrc_A_mean": np.arange(10.0)[::-1]})
    scores = pd.DataFrame({t: np.arange(10.0) for t in config.TARGETS})
    table = agreement_with_nrc(df, scores)
    assert set(table.source) == {"a", "b"}
    assert table.loc[table.source == "a", "rho_nrc_V_mean"].item() == pytest.approx(1.0)
