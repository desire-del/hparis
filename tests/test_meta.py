# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.meta` (`MetaStack`) and `EnsembleScorer` integration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble import EnsembleScorer
from hparis.meta import (
    ARO,
    DEFAULT_COMPONENTS,
    VAL,
    MetaStack,
    fit_nonneg_ridge,
    fit_simplex_ccc,
    fit_simplex_ridge,
)
from hparis.unsup_predict import needed_columns


def _synthetic_meta_data(n: int = 240, seed: int = 0):
    rng = np.random.default_rng(seed)
    xv = pd.DataFrame(
        {c: rng.normal(0.0, 1.0, n) for c in DEFAULT_COMPONENTS["en"][VAL]}
    )
    xa = pd.DataFrame(
        {c: rng.normal(0.0, 1.0, n) for c in DEFAULT_COMPONENTS["en"][ARO]}
    )
    yv = 0.65 * xv["transfer"] + 0.30 * xv["emobank"] + 0.25 * xv["vader"] + rng.normal(0, 0.2, n)
    ya = 0.60 * xa["transfer"] + 0.45 * xa["emobank"] + 0.15 * xa["lex_peak"] + rng.normal(0, 0.2, n)
    return {VAL: xv, ARO: xa}, {VAL: yv.to_numpy(), ARO: ya.to_numpy()}


def test_simplex_and_nonneg_ridge_weights():
    """Constrained weight solvers stay non-negative, sum to 1, and favour strong signals."""
    x_by_t, y_by_t = _synthetic_meta_data(300, seed=1)
    x = x_by_t[VAL].to_numpy()
    y = y_by_t[VAL]

    for w in (
        fit_simplex_ridge(x, y, shrink=0.05),
        fit_simplex_ccc(x, y, shrink=0.05),
        fit_nonneg_ridge(x, y, alpha=10.0),
    ):
        assert w.shape == (x.shape[1],)
        assert (w >= 0.0).all()
        assert w.sum() == pytest.approx(1.0)
        # transfer (col 4) dominates nrc (col 0) and warriner (col 2)
        assert w[4] > w[0]
        assert w[4] > w[2]


@pytest.mark.parametrize("mode", ["simplex_ridge", "simplex_ccc", "nonneg_ridge", "lgb"])
def test_meta_stack_modes_fit_predict_save_load(mode: str, tmp_path):
    """All MetaStack modes fit, route EN/FR/other, handle NaN and round-trip via joblib."""
    x_by_t, y_by_t = _synthetic_meta_data(240, seed=2)
    meta = MetaStack(mode=mode, shrink=0.05, alpha=10.0).fit(x_by_t, y_by_t)

    for lang in ("en", "fr", "other"):
        for tgt in config.TARGETS:
            w = meta.weights[lang][tgt]
            assert sum(w.values()) == pytest.approx(1.0)
            assert all(v >= 0.0 for v in w.values())

    lang = pd.Series(["en"] * 80 + ["fr"] * 80 + ["other"] * 80)
    z_test = {t: df.copy() for t, df in x_by_t.items()}
    z_test[VAL].loc[0, "warriner"] = np.nan
    z_test[ARO].loc[1, "lex_peak"] = np.nan

    pred = meta.predict(z_test, lang)
    assert set(pred) == set(config.TARGETS)
    for tgt in config.TARGETS:
        assert len(pred[tgt]) == len(lang)
        assert np.isfinite(pred[tgt].to_numpy()).all()

    # Italy ('other') valence uses nrc alone; arousal uses equal mean of nrc and nrc_peak
    np.testing.assert_allclose(
        pred[VAL].iloc[160:].to_numpy(), z_test[VAL]["nrc"].iloc[160:].to_numpy(),
    )
    np.testing.assert_allclose(
        pred[ARO].iloc[160:].to_numpy(),
        0.5 * (z_test[ARO]["nrc"].iloc[160:] + z_test[ARO]["nrc_peak"].iloc[160:]).to_numpy(),
    )

    path = tmp_path / f"meta_{mode}.joblib"
    meta.save(path)
    loaded = MetaStack.load(path)
    assert "MetaStack(" in loaded.summary()
    for tgt in config.TARGETS:
        pd.testing.assert_series_equal(pred[tgt], loaded.predict(z_test, lang)[tgt])


def test_meta_stack_fit_x_by_lang_routes_language_specific_training():
    """`x_by_lang` lets `fr` learn weights from a distinct feature table (e.g. discourse transfer)."""
    x_en, y_by_t = _synthetic_meta_data(200, seed=5)
    x_fr = {t: df.copy() for t, df in x_en.items()}
    # Make FR `transfer` pure noise while `nrc` carries the signal
    rng = np.random.default_rng(6)
    for t in (VAL, ARO):
        x_fr[t]["transfer"] = rng.normal(0.0, 1.0, len(x_fr[t]))
        x_fr[t]["nrc"] = y_by_t[t]
    meta = MetaStack(mode="simplex_ridge", shrink=0.05).fit(x_en, y_by_t, x_by_lang={"fr": x_fr})
    assert meta.weights["en"][VAL]["transfer"] > meta.weights["en"][VAL]["nrc"]
    assert meta.weights["fr"][VAL]["nrc"] > meta.weights["fr"][VAL]["transfer"]


def test_meta_stack_optional_fan_weight():
    """Optional `fan_weight` blends French FAN only where finite and leaves EN unchanged."""
    x_by_t, y_by_t = _synthetic_meta_data(120, seed=3)
    m0 = MetaStack(fan_weight=0.0).fit(x_by_t, y_by_t)
    m1 = MetaStack(fan_weight=0.2).fit(x_by_t, y_by_t)

    z = {t: df.copy() for t, df in x_by_t.items()}
    z[VAL]["fan"] = np.concatenate([np.full(60, np.nan), np.full(30, 2.0), np.full(30, np.nan)])
    z[ARO]["fan"] = z[VAL]["fan"].copy()
    lang = pd.Series(["en"] * 60 + ["fr"] * 60)

    p0, p1 = m0.predict(z, lang), m1.predict(z, lang)
    np.testing.assert_allclose(p0[VAL].iloc[:60], p1[VAL].iloc[:60])
    np.testing.assert_allclose(p0[VAL].iloc[90:], p1[VAL].iloc[90:])
    assert not np.allclose(p0[VAL].iloc[60:90], p1[VAL].iloc[60:90])


class _FakeEmo:
    def predict(self, texts: pd.Series) -> np.ndarray:
        n = np.array([len(t.split()) for t in texts], dtype=float)
        return np.column_stack([2.5 + 0.1 * n, 2.2 + 0.15 * n])


class _FakeVader:
    def score_sentences(self, sentences: pd.Series) -> pd.DataFrame:
        n = sentences.str.split().str.len().astype(float)
        return pd.DataFrame({"valence": 0.1 * n - 0.3, "arousal": 0.2 + 0.05 * n}, index=sentences.index)


class _FakeTransfer:
    feature_cols = ("ctx_fake", "nrc_V_mean")

    def fit_target_scaler(self, df: pd.DataFrame) -> _FakeTransfer:
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        v = 2.0 + 1.5 * df["ctx_fake"].to_numpy(float)
        a = 2.0 + 1.2 * df["ctx_fake"].to_numpy(float)
        return pd.DataFrame({VAL: v, ARO: a}, index=df.index)


def test_ensemble_with_meta_stack_end_to_end(tmp_path):
    """EnsembleScorer with MetaStack keeps required_columns, [0,1] bounds, Italy fallback, joblib."""
    rng = np.random.default_rng(7)
    n = 120
    sources = np.array(["uk_commons", "us_congress", "assemblee", "senat"] * (n // 4))
    en_t = ["good debate", "bad crisis", "calm vote today", "good calm speech"]
    fr_t = ["joie forte", "crise longue", "calme relatif", "joie calme"]
    texts = [en_t[i % 4] if s in {"uk_commons", "us_congress"} else fr_t[i % 4] for i, s in enumerate(sources)]
    df = pd.DataFrame({
        config.ID_COL: np.arange(n),
        config.TEXT_COL: texts,
        "source": sources,
        "nrc_hit_count_log": np.log1p(rng.integers(2, 40, n)),
        "nrc_V_mean": rng.normal(0.56, 0.06, n),
        "nrc_V_std": np.full(n, 0.12),
        "nrc_A_mean": rng.normal(0.46, 0.05, n),
        "nrc_A_std": np.full(n, 0.10),
        "ctx_fake": rng.normal(0.5, 0.2, n),
    })

    war = LexiconScorer(pd.DataFrame({"valence": [8.0, 2.0, 6.0], "arousal": [7.5, 3.0, 4.5]},
                                     index=["good", "bad", "calm"]), "warriner")
    fan = LexiconScorer(pd.DataFrame({"valence": [7.5, 2.5, 5.5], "arousal": [6.5, 3.5, 5.0]},
                                     index=["joie", "crise", "calme"]), "fan")

    x_m, y_m = _synthetic_meta_data(160, seed=9)
    meta = MetaStack().fit(x_m, y_m)

    base = EnsembleScorer(
        emobank_model=_FakeEmo(), warriner=war, fan=fan, vader=_FakeVader(),
        transfer=_FakeTransfer(), drop={ARO: ["vader"]}, restandardize=True,
    ).fit(df)
    stacked = EnsembleScorer(
        emobank_model=_FakeEmo(), warriner=war, fan=fan, vader=_FakeVader(),
        transfer=_FakeTransfer(), drop={ARO: ["vader"]}, restandardize=True, meta=meta,
    ).fit(df)

    cols = needed_columns("ensemble", stacked)
    assert "ctx_fake" in cols and "nrc_V_mean" in cols

    p_base, p_stack = base.predict(df), stacked.predict(df)
    assert list(p_stack.columns) == config.TARGETS
    assert p_stack.notna().all().all()
    assert ((p_stack >= 0.0) & (p_stack <= 1.0)).all().all()
    assert not np.allclose(p_base.to_numpy(), p_stack.to_numpy())

    # Italy (no source): uses NRC-only components without NaN
    p_it = stacked.predict(df.drop(columns="source"))
    assert p_it.notna().all().all()
    assert ((p_it >= 0.0) & (p_it <= 1.0)).all().all()

    path = tmp_path / "ensemble_meta.joblib"
    stacked.save(path)
    pd.testing.assert_frame_equal(p_stack, EnsembleScorer.load(path).predict(df))
