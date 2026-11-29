# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.ensemble, purely on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble import EnsembleScorer, lexicon_peak


class FakeEmoBank:
    """Deterministic stub returning (n, 2) valence/arousal scores from text shape."""

    def predict(self, texts: pd.Series) -> np.ndarray:
        """Return synthetic (n, 2) scores with non-zero variance on both axes."""
        lengths = np.array([len(t) for t in texts], dtype=float)
        words = np.array([len(t.split()) for t in texts], dtype=float)
        valence = 2.5 + 0.05 * lengths
        arousal = 2.0 + 0.2 * words
        return np.column_stack([valence, arousal])


@pytest.fixture
def toy() -> pd.DataFrame:
    """120 synthetic speeches across English and French parliaments."""
    rng = np.random.default_rng(0)
    n = 120
    sources = np.array(["uk_commons", "us_congress", "assemblee", "senat"] * (n // 4))
    en_texts = ["good", "bad debate", "calm session today", "good calm debate"]
    fr_texts = ["joie", "crise majeure", "calme relatif ici", "joie calme"]
    texts = [
        en_texts[i % len(en_texts)] if s in {"uk_commons", "us_congress"}
        else fr_texts[i % len(fr_texts)]
        for i, s in enumerate(sources)
    ]
    hits = rng.integers(2, 50, n)
    return pd.DataFrame({
        config.ID_COL: np.arange(n),
        config.TEXT_COL: texts,
        "source": sources,
        "nrc_hit_count_log": np.log1p(hits),
        "nrc_V_mean": rng.normal(0.56, 0.06, n),
        "nrc_V_std": np.full(n, 0.13),
        "nrc_A_mean": rng.normal(0.46, 0.05, n),
        "nrc_A_std": np.full(n, 0.11),
    })


@pytest.fixture
def fitted_ensemble(toy: pd.DataFrame) -> EnsembleScorer:
    """EnsembleScorer fitted on synthetic speeches with stubbed EmoBank and lexicons."""
    warriner_df = pd.DataFrame(
        {"valence": [8.0, 2.0, 6.0], "arousal": [7.5, 3.0, 4.5]},
        index=["good", "bad", "calm"],
    )
    fan_df = pd.DataFrame(
        {"valence": [7.5, 2.5, 5.5], "arousal": [6.5, 3.5, 5.0]},
        index=["joie", "crise", "calme"],
    )
    scorer = EnsembleScorer(
        emobank_model=FakeEmoBank(),
        warriner=LexiconScorer(warriner_df, "warriner"),
        fan=LexiconScorer(fan_df, "fan"),
    )
    return scorer.fit(toy)


def test_non_applicable_components_are_nan(fitted_ensemble, toy):
    """English components are NaN on French speeches, and FAN is NaN on English ones."""
    comps = fitted_ensemble.components(toy)
    en = toy["source"].isin(["uk_commons", "us_congress"])
    fr = toy["source"].isin(["assemblee", "senat"])
    assert comps["nrc"].notna().all().all()
    assert comps["emobank"].loc[fr].isna().all().all()
    assert comps["warriner"].loc[fr].isna().all().all()
    assert comps["fan"].loc[en].isna().all().all()
    assert comps["emobank"].loc[en].notna().all().all()
    assert comps["warriner"].loc[en].notna().all().all()
    assert comps["fan"].loc[fr].notna().all().all()


def test_predict_returns_targets_in_unit_interval_without_nan(fitted_ensemble, toy):
    """Predictions have config.TARGETS columns, stay in [0, 1] and contain no NaN."""
    pred = fitted_ensemble.predict(toy)
    assert list(pred.columns) == config.TARGETS
    assert pred.notna().all().all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all().all()


def test_without_source_uses_only_nrc(fitted_ensemble, toy):
    """A dataset without `source` (Italy) falls back to the NRC-based components only.

    Valence comes from `nrc` alone; arousal from `nrc` and its upper tail `nrc_peak`.
    """
    italy = toy.drop(columns="source")
    comps = fitted_ensemble.components(italy)
    assert comps["nrc"].notna().all().all()
    for name in ("emobank", "warriner", "fan", "lex_peak"):
        assert comps[name].isna().all().all()
    pred = fitted_ensemble.predict(italy)
    assert pred.notna().all().all()
    out_mu, out_sd = fitted_ensemble.stats["output"][config.TARGETS[0]]
    nrc_mu, nrc_sd = fitted_ensemble.stats["nrc"][config.TARGETS[0]]
    expected = (out_mu + out_sd * (comps["nrc"][config.TARGETS[0]] - nrc_mu) / nrc_sd)
    np.testing.assert_allclose(pred[config.TARGETS[0]], expected.clip(0.0, 1.0))
    assert comps["nrc_peak"][config.TARGETS[1]].notna().all()


def test_save_and_load_round_trip(fitted_ensemble, toy, tmp_path):
    """Saving and reloading an EnsembleScorer reproduces identical predictions."""
    path = tmp_path / "ensemble.joblib"
    fitted_ensemble.save(path)
    loaded = EnsembleScorer.load(path)
    assert loaded.peak_params == fitted_ensemble.peak_params
    pd.testing.assert_frame_equal(loaded.predict(toy), fitted_ensemble.predict(toy))


def test_lexicon_peak_order_stat_reduces_length_inflation():
    """Debiased top-k lexicon_peak lowers the expected gap between short and long texts."""
    rng = np.random.default_rng(42)
    words = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(200)]
    norms = pd.DataFrame(
        {"valence": np.full(200, 5.0), "arousal": rng.normal(5.0, 1.0, 200)},
        index=words,
    )
    scorer = LexiconScorer(norms, "synth")
    short = pd.Series([" ".join(rng.choice(words, 4)) for _ in range(150)])
    long = pd.Series([" ".join(rng.choice(words, 80)) for _ in range(150)])
    raw_gap = lexicon_peak(scorer, long, top_k=3).mean() - lexicon_peak(scorer, short, top_k=3).mean()
    deb_gap = (lexicon_peak(scorer, long, top_k=3, within_std=1.0).mean()
               - lexicon_peak(scorer, short, top_k=3, within_std=1.0).mean())
    assert raw_gap > 0.5
    assert abs(deb_gap) < abs(raw_gap) / 3


def test_nrc_peak_handles_single_hit_without_zero_std_drop(fitted_ensemble, toy):
    """A speech with 1 NRC hit (std=0) gets shrunk std instead of collapsing to its mean."""
    short = toy.iloc[:2].copy()
    short["nrc_hit_count_log"] = np.log1p([1, 1])
    short["nrc_A_std"] = 0.0
    comps = fitted_ensemble.components(short)
    arousal = config.TARGETS[1]
    assert (comps["nrc_peak"][arousal] > short["nrc_A_mean"]).all()


class FakeVader:
    """Stub with the VaderScorer interface: valence/arousal from word counts."""

    def score_sentences(self, sentences: pd.Series) -> pd.DataFrame:
        """Return deterministic per-sentence scores."""
        n = sentences.str.split().str.len().astype(float)
        return pd.DataFrame({"valence": 0.1 * n, "arousal": 0.5 + 0.0 * n}, index=sentences.index)


def test_vader_component_english_only_and_output_scale(fitted_ensemble, toy):
    """VADER applies to English speeches only, and `output_scale` sets the output moments."""
    fitted_ensemble.vader = FakeVader()
    comps = fitted_ensemble.components(toy)
    en = toy["source"].isin(["uk_commons", "us_congress"])
    assert comps["vader"].loc[en].notna().all().all()
    assert comps["vader"].loc[~en].isna().all().all()
    target = config.TARGETS[0]
    fitted_ensemble.output_scale = {target: (0.5, 0.0)}
    np.testing.assert_allclose(fitted_ensemble.predict(toy)[target], 0.5)


class FakeTransfer:
    """Stub transfer component that needs two provided feature columns."""

    feature_cols = ("ctx_fake", "nrc_V_mean")

    def fit_target_scaler(self, df: pd.DataFrame) -> "FakeTransfer":
        """No-op unsupervised scaler fit."""
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return synthetic scores derived from `ctx_fake`."""
        return pd.DataFrame({t: df["ctx_fake"].to_numpy(dtype=float) for t in config.TARGETS},
                            index=df.index)


def test_transfer_columns_are_requested_and_missing_ones_raise(fitted_ensemble, toy):
    """Transfer inputs are read at predict time, and a missing one raises instead of skipping."""
    from hparis.ensemble import COLUMNS
    from hparis.unsup_predict import needed_columns

    assert fitted_ensemble.required_columns() == COLUMNS
    fitted_ensemble.transfer = FakeTransfer()
    cols = needed_columns("ensemble", fitted_ensemble)
    assert "ctx_fake" in cols and cols.count("nrc_V_mean") == 1

    with_ctx = toy.assign(ctx_fake=np.linspace(0.0, 1.0, len(toy)))
    fitted_ensemble.fit(with_ctx)
    assert "transfer" in fitted_ensemble.components(with_ctx)
    with pytest.raises(ValueError, match="ctx_fake"):
        fitted_ensemble.predict(toy)


def test_family_weighting_and_restandardize(fitted_ensemble, toy):
    """Family weighting changes the mix; restandardize restores the target output spread."""
    target = config.TARGETS[1]
    base = fitted_ensemble.predict(toy)[target]
    fitted_ensemble.family_weighting = True
    fitted_ensemble.stats["combined"] = {
        t: (float(s.mean()), float(s.std()))
        for t, s in fitted_ensemble._combine(fitted_ensemble.components(toy)).items()
    }
    fitted_ensemble.restandardize = True
    fitted_ensemble.output_scale = {target: (0.5, 0.1)}
    pred = fitted_ensemble.predict(toy)[target]
    assert not np.allclose(pred, base)
    assert pred.std() == pytest.approx(0.1, rel=0.05)
    fitted_ensemble.drop = {target: ["nrc_peak", "lex_peak"]}
    assert fitted_ensemble.predict(toy)[target].notna().all()


class FakeFrNRC:
    """Stub with the FrenchNRCScorer interface."""

    def score(self, texts: pd.Series) -> pd.DataFrame:
        """Constant per-speech scores with one NaN (too few hits)."""
        out = pd.DataFrame({"valence": 0.8, "arousal": 0.6}, index=texts.index)
        out.iloc[0] = np.nan
        return out


def test_fr_nrc_component_is_french_only(fitted_ensemble, toy):
    """fr_nrc scores French speeches only and leaves English ones empty."""
    fitted_ensemble.fr_nrc = FakeFrNRC()
    comps = fitted_ensemble.components(toy)
    fr = toy["source"].isin(["assemblee", "senat"])
    assert comps["fr_nrc"].loc[~fr].isna().all().all()
    assert comps["fr_nrc"].loc[fr].notna().any().any()


def test_arousal_teacher_mix_changes_only_arousal(fitted_ensemble, toy):
    """Mixing the EmoBank teacher into arousal leaves valence untouched."""
    pytest.importorskip("lightgbm")  # MetaStack imports LightGBM
    from hparis.meta import MetaStack

    lang = pd.Series("en", index=toy.index).where(toy["source"].isin(["uk_commons", "us_congress"]), "fr")
    comps = fitted_ensemble.components(toy)
    v, a = config.TARGETS
    fitted_ensemble.meta = MetaStack(mode="simplex_ridge", components={
        "en": {v: ("nrc", "emobank"), a: ("nrc", "emobank")},
        "fr": {v: ("nrc",), a: ("nrc",)},
        "other": {v: ("nrc",), a: ("nrc",)},
    })
    z = {t: pd.DataFrame({n: (c[t] - fitted_ensemble.stats[n][t][0]) / fitted_ensemble.stats[n][t][1]
                          for n, c in comps.items() if n in fitted_ensemble.stats}).fillna(0.0)
         for t in config.TARGETS}
    y = {t: z[t].mean(axis=1).to_numpy() for t in config.TARGETS}
    fitted_ensemble.meta.fit(z, y)
    base = fitted_ensemble._combine(comps, lang)
    fitted_ensemble.arousal_teacher_mix = 0.5
    mixed = fitted_ensemble._combine(comps, lang)
    np.testing.assert_allclose(mixed[config.TARGETS[0]], base[config.TARGETS[0]])
    assert not np.allclose(mixed[config.TARGETS[1]], base[config.TARGETS[1]])
