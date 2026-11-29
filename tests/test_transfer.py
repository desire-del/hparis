# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for NRC/CTX feature reproduction and TransferScorer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble import EnsembleScorer
from hparis.features_repro import CTX_COLS, NRC_COLS, NRC_CTX_NOLEN_COLS, extract_nrc_ctx
from hparis.transfer import TransferScorer

TOY_VAD = {
    "happy": (0.90, 0.70, 0.80),
    "joy": (0.85, 0.65, 0.75),
    "angry": (0.15, 0.85, 0.60),
    "sad": (0.20, 0.30, 0.25),
    "calm": (0.55, 0.20, 0.50),
}


def test_extract_nrc_ctx_columns_and_values():
    """Exact counts, means, negation/intensifier scopes, punct context and empty fallback."""
    texts = pd.Series([
        "very happy joy! not angry? sad happy",
        "",
        "unmatched tokens only",
    ], index=[10, 20, 30])
    out = extract_nrc_ctx(texts, vad=TOY_VAD)

    assert list(out.columns) == NRC_COLS + CTX_COLS
    assert list(out.index) == [10, 20, 30]
    assert np.isfinite(out.to_numpy()).all()

    # Row 10: matched tokens are happy, joy, angry, sad, happy (5 hits out of 7 words)
    assert out.loc[10, "nrc_hit_count_log"] == pytest.approx(np.log1p(5))
    assert out.loc[10, "nrc_word_coverage"] == pytest.approx(5 / 7)
    assert out.loc[10, "nrc_V_mean"] == pytest.approx(np.mean([0.90, 0.85, 0.15, 0.20, 0.90]))
    assert out.loc[10, "nrc_A_max"] == pytest.approx(0.85)
    assert out.loc[10, "ctx_negation_scope_hit_fraction"] > 0.0
    assert out.loc[10, "ctx_intensifier_scope_hit_fraction"] > 0.0
    assert out.loc[10, "ctx_before_exclamation_arousal_mean"] == pytest.approx(np.mean([0.70, 0.65]))
    assert out.loc[10, "ctx_after_question_valence_mean"] == pytest.approx(np.mean([0.20, 0.90]))
    assert out.loc[10, "ctx_mixed_valence_local_fraction"] > 0.0

    # Empty / unmatched fallbacks
    for idx in (20, 30):
        assert out.loc[idx, "nrc_V_mean"] == pytest.approx(0.5)
        assert out.loc[idx, "nrc_A_std"] == pytest.approx(0.0)
        assert out.loc[idx, "ctx_before_exclamation_arousal_mean"] == pytest.approx(0.5)
        assert out.loc[idx, "ctx_emotional_run_max"] == pytest.approx(0.0)


def _synthetic_feature_frame(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = NRC_CTX_NOLEN_COLS
    data = rng.normal(0.5, 0.1, size=(n, len(cols)))
    df = pd.DataFrame(data, columns=cols)
    yv = 2.0 + 3.0 * df["nrc_V_mean"].to_numpy() - 1.5 * df["ctx_extreme_negative_fraction"].to_numpy()
    ya = 2.0 + 2.5 * df["nrc_A_mean"].to_numpy() + 1.0 * df["ctx_high_arousal_fraction"].to_numpy()
    return df, yv + rng.normal(0, 0.05, n), ya + rng.normal(0, 0.05, n)


def test_transfer_scorer_fit_predict_save_load(tmp_path):
    """TransferScorer fits with/without ParlaSent, aligns target domain, and round-trips."""
    x_eb, yv, ya = _synthetic_feature_frame(80, seed=1)
    x_ps, yv_ps, _ = _synthetic_feature_frame(40, seed=2)

    scorer = TransferScorer().fit(x_eb, yv, ya, x_ps, yv_ps)
    pred_raw = scorer.predict(x_eb)
    assert list(pred_raw.columns) == config.TARGETS
    assert pred_raw.shape == (len(x_eb), 2)
    assert np.corrcoef(pred_raw[config.TARGETS[0]], yv)[0, 1] > 0.90
    assert np.corrcoef(pred_raw[config.TARGETS[1]], ya)[0, 1] > 0.90

    # Shifted target domain (affine shift) aligned via fit_target_scaler
    x_shifted = x_eb * 0.7 + 0.15
    scorer.fit_target_scaler(x_shifted)
    pred_aligned = scorer.predict(x_shifted)
    assert np.corrcoef(pred_aligned[config.TARGETS[0]], yv)[0, 1] > 0.90

    path = tmp_path / "transfer.joblib"
    scorer.save(path)
    loaded = TransferScorer.load(path)
    pd.testing.assert_frame_equal(pred_aligned, loaded.predict(x_shifted))


def test_ensemble_optional_transfer_component():
    """EnsembleScorer stays unchanged when transfer=None and integrates it when provided."""
    x_eb, yv, ya = _synthetic_feature_frame(60, seed=3)
    transfer = TransferScorer().fit(x_eb, yv, ya)

    df = x_eb.copy()
    df[config.ID_COL] = np.arange(len(df))
    df[config.TEXT_COL] = ["happy calm speech"] * 30 + ["angry sad speech"] * 30
    df["source"] = ["uk_commons"] * 30 + ["assemblee"] * 30
    df["nrc_hit_count_log"] = np.log1p(10.0)
    df["nrc_word_coverage"] = 0.5
    df["nrc_V_std"] = 0.15
    df["nrc_A_std"] = 0.15

    norms = pd.DataFrame({"valence": [7.0, 3.0], "arousal": [6.0, 7.0]}, index=["happy", "angry"])
    lex = LexiconScorer(norms, "toy")

    class _DummyEmo:
        def predict(self, texts):
            return np.full((len(texts), 2), [3.0, 3.0])

    base = EnsembleScorer(emobank_model=_DummyEmo(), warriner=lex, fan=lex, arousal_peaks=False)
    base.fit(df)
    assert "transfer" not in base.components(df)
    p_base = base.predict(df)

    with_tr = EnsembleScorer(
        emobank_model=_DummyEmo(), warriner=lex, fan=lex, arousal_peaks=False, transfer=transfer,
    )
    with_tr.fit(df)
    assert "transfer" in with_tr.components(df)
    assert with_tr.transfer.target_scaler is not None
    p_tr = with_tr.predict(df)
    assert p_tr.shape == p_base.shape
    assert np.isfinite(p_tr.to_numpy()).all()
    assert not np.allclose(p_tr.to_numpy(), p_base.to_numpy())
