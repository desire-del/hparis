# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for the EmoBank text model, on a synthetic corpus (CI has no dataset)."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.emobank import (
    PunctuationFeatures,
    agreement_with_nrc,
    build_model,
    predict_targets,
    punct_tokenize,
    rescale_to_emobank,
    tune_and_evaluate,
)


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


def test_rescale_to_emobank_matches_reference_moments():
    """Standardized rescaling matches the reference mean and std."""
    raw = pd.Series([0.1, 0.3, 0.5, 0.7, 0.9])
    ref = pd.Series([2.0, 3.0, 4.0, 3.5, 2.5])
    rescaled = rescale_to_emobank(raw, ref)
    assert rescaled.mean() == pytest.approx(ref.mean(), abs=1e-6)
    # Population std (ddof=0) on both sides, the convention used by rescale_to_emobank.
    assert np.std(rescaled) == pytest.approx(np.std(ref.to_numpy()), abs=1e-6)


def test_semeval_extra_valence_and_backward_compat():
    """Extra valence data trains DualAxisTextModel and build_model stays 2D-compatible."""
    eb = _toy_emobank()
    semeval = pd.DataFrame({"text": ["wonderful joy", "terrible hate"] * 30, "V_raw": [0.9, 0.1] * 30})
    model, report = tune_and_evaluate(eb, semeval_df=semeval, semeval_weight=1.0)
    assert report["semeval_n"] == 60
    assert report["test_spearman"]["V"] > 0.8
    assert model.predict(pd.Series(["wonderful joy", "terrible hate"])).shape == (2, 2)

    legacy = build_model(alpha=3.0).fit(eb["text"], eb[["V", "A"]].to_numpy())
    assert legacy.predict(eb["text"].iloc[:3]).shape == (3, 2)


def test_punct_tokenize_and_features():
    """Punctuation tokenizer and 5-feature extractor preserve expressive cues."""
    tokens = punct_tokenize("What?! Really... NO!! Stop!")
    assert tokens == ["what", "?", "!", "really", "...", "no", "__ALLCAPS__", "!!", "stop", "!"]

    feats = PunctuationFeatures().transform(["NO!! Wait...?", "calm sentence"])
    assert feats.shape == (2, 5)
    np.testing.assert_allclose(feats[0], [2.0, 1.0, 1.0, 0.5, 1.0])
    np.testing.assert_allclose(feats[1], [0.0, 0.0, 0.0, 0.0, 0.0])


def test_punctuation_model_learns_expressive_arousal():
    """With punctuation=True, the text model learns arousal from '!' and ALLCAPS."""
    rng = np.random.default_rng(7)
    n = 240
    bases = [("good great", 4.0), ("table chair", 3.0), ("bad awful", 2.0)]
    texts, v_vals, a_vals = [], [], []
    for _ in range(n):
        base, v_base = bases[int(rng.integers(0, 3))]
        loud = bool(rng.integers(0, 2))
        text = f"{base.upper()}!! ..." if loud else f"{base}."
        texts.append(text)
        v_vals.append(v_base + rng.normal(0, 0.05))
        a_vals.append((4.2 if loud else 2.2) + rng.normal(0, 0.05))
    split = ["train"] * 160 + ["dev"] * 40 + ["test"] * 40
    df = pd.DataFrame({"text": texts, "V": v_vals, "A": a_vals, "split": split})
    model, report = tune_and_evaluate(df, punctuation=True)
    assert report["punctuation"] is True
    assert report["test_spearman"]["V"] > 0.8
    assert report["test_spearman"]["A"] > 0.6
    assert report["test_pearson"]["A"] > 0.9
    assert model.predict(pd.Series(["GOOD GREAT!!", "bad awful."])).shape == (2, 2)
