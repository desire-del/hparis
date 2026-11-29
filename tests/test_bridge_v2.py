# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the v2 bridge (hparis.bridge_v2) and the neural teacher option."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.bridge_v2 import (
    AveragedRegressor,
    BridgeV2,
    adversarial_auc,
    candidate_columns,
    rescore_sample,
    run_audit,
    v2_bridge_columns,
)
from hparis.columns import REACTION_COLS
from hparis.v7_mimic import EmoBankMimic, RatingScaleTeacher, rating_to_unit

V, A = config.TARGETS


def _frame(n: int, source: str, seed: int) -> pd.DataFrame:
    """Speeches whose translation columns carry the signal; one native column encodes language."""
    rng = np.random.default_rng(seed)
    french = source in ("assemblee", "senat")
    share = rng.uniform(0, 1, n)
    return pd.DataFrame({
        "source": source,
        "date": [f"2021-02-{1 + i % 20:02d}" for i in range(n)],
        "nrc_V_mean": share + rng.normal(0, 0.05, n),
        "nrc_A_mean": 1 - share + rng.normal(0, 0.05, n),
        "nrc_D_mean": rng.normal(0, 1, n),
        "en_thanks_density": rng.uniform(0, 1, n),
        "glove_mean_00": share * 0.5 + rng.normal(0, 0.1, n),
        "native_nonascii_character_fraction": rng.uniform(0.04, 0.06, n) if french
        else rng.uniform(0.0, 0.01, n),
        "native_question_sentence_fraction": rng.uniform(0, 1, n),
        "native_applause_cue": rng.integers(0, 2, n),
        "log_n_words": rng.normal(5, 1, n),
    })


def test_adversarial_auc_flags_language_columns() -> None:
    """A column that encodes the language has AUC ~1; a shared one stays near 0.5."""
    en, fr = _frame(400, "uk_commons", 0), _frame(400, "assemblee", 1)
    auc = adversarial_auc(en, fr, ["native_nonascii_character_fraction",
                                   "native_question_sentence_fraction", "nrc_V_mean"])
    assert auc["native_nonascii_character_fraction"] > 0.99
    assert auc["native_question_sentence_fraction"] < 0.6
    assert (auc >= 0.5).all()


def test_v2_columns_drop_flagged_native_reactions_and_surface() -> None:
    """Flagged native_* columns, reaction cues and source-language surface columns are out."""
    header = list(_frame(5, "uk_commons", 2).columns)
    auc = pd.Series({"native_nonascii_character_fraction": 0.95,
                     "native_question_sentence_fraction": 0.55, "nrc_V_mean": 0.9})
    cols = v2_bridge_columns(header, auc)
    assert "native_nonascii_character_fraction" not in cols
    assert "native_question_sentence_fraction" in cols
    assert {"nrc_V_mean", "nrc_A_mean", "nrc_D_mean", "glove_mean_00", "en_thanks_density"} <= set(cols)
    assert not set(REACTION_COLS) & set(cols)
    assert "log_n_words" not in candidate_columns(header)


def test_bridge_v2_fidelity_and_mlp_average() -> None:
    """Out-of-fold fidelity is high on a learnable target; forced MLP gives an average."""
    df = _frame(600, "us_congress", 3)
    teacher = {V: df["nrc_V_mean"] * 0.02 + 0.5, A: df["nrc_A_mean"] * 0.01 + 0.5}
    cols = ["nrc_V_mean", "nrc_A_mean", "en_thanks_density"]
    bridge = BridgeV2(feature_cols_by_target={t: cols for t in config.TARGETS},
                      use_mlp=True, n_folds=3, n_jobs=1).fit(df, teacher)
    assert bridge.fidelity[V] > 0.9 and bridge.fidelity[A] > 0.9
    assert set(bridge.oof_fidelity[V]) == {"lgbm", "mlp", "lgbm_mlp"}
    assert isinstance(bridge.models[V], AveragedRegressor)
    x = df[cols].to_numpy(np.float32)
    pred = bridge.models[V].predict(x)
    assert abs(pred.mean() - teacher[V].mean()) < 0.005  # raw teacher scale is kept
    off = BridgeV2(feature_cols_by_target={t: cols for t in config.TARGETS},
                   use_mlp=False, n_folds=3, n_jobs=1).fit(df, teacher)
    assert "mlp" not in off.oof_fidelity[V] and not off.mlp_kept[V]


def test_run_audit_report_and_mimic_routing() -> None:
    """The audit drops the language-encoding column; the mimic uses the bridge on French rows."""
    en = pd.concat([_frame(300, "uk_commons", 4), _frame(300, "us_congress", 5)], ignore_index=True)
    en[V] = (en["nrc_V_mean"] * 0.02 + 0.5).astype(np.float32)
    en[A] = (en["nrc_A_mean"] * 0.01 + 0.5).astype(np.float32)
    fr = _frame(300, "senat", 6)
    bridge, report = run_audit({"en": en, "fr": fr}, n_adv=300, use_mlp=False, compare_old=False)
    assert "native_nonascii_character_fraction" in report["flagged"]
    assert "native_nonascii_character_fraction" not in bridge.all_feature_cols
    assert set(report["oof_v2"]) == set(config.TARGETS)

    mimic = EmoBankMimic(text_model=None, bridge=bridge)
    fr_rows = fr.assign(**{config.ID_COL: range(len(fr)), config.TEXT_COL: "ignored"})
    raw = mimic.raw_scores(fr_rows)
    assert np.corrcoef(raw[V], fr_rows["nrc_V_mean"])[0, 1] > 0.9
    assert not set(REACTION_COLS) & set(mimic.required_columns())


class _Rated:
    """Stand-in neural model returning ratings outside [1, 5] to test the absence of clipping."""

    def predict_1_5(self, texts) -> np.ndarray:
        n = len(texts)
        return np.column_stack([np.full(n, 5.4), np.full(n, 0.8)])


def test_rating_scale_teacher_is_unclipped() -> None:
    """The adapter returns raw 1-5 ratings; the mimic maps them affinely, without clipping."""
    mimic = EmoBankMimic(text_model=RatingScaleTeacher(_Rated()))
    scores = mimic.teacher_scores(pd.Series(["One sentence. Another one!"]))
    np.testing.assert_allclose(scores.to_numpy()[0], rating_to_unit(np.array([5.4, 0.8])))
    assert scores.to_numpy()[0, 0] > 1.0 and scores.to_numpy()[0, 1] < 0.0


def test_rescore_sample_replaces_targets_by_id(tmp_path) -> None:
    """Cached targets are replaced by the new teacher's, matched by id, row order kept."""
    train = pd.DataFrame({config.ID_COL: [10, 11, 12, 13],
                          config.TEXT_COL: ["a", "bb", "ccc", "dddd"]})
    path = tmp_path / "train.csv"
    train.to_csv(path, index=False)
    en = pd.DataFrame({config.ID_COL: [12, 10], "source": "uk_commons", V: 0.0, A: 0.0})
    fr = pd.DataFrame({config.ID_COL: [99], "source": "senat"})

    def teacher(text: pd.Series) -> pd.DataFrame:
        n = text.str.len().to_numpy(dtype=float)
        return pd.DataFrame({V: n, A: -n}, index=text.index)

    out = rescore_sample({"en": en, "fr": fr}, teacher, chunksize=2, path=path)
    np.testing.assert_allclose(out["en"][V], [3.0, 1.0])
    np.testing.assert_allclose(out["en"][A], [-3.0, -1.0])
    assert out["fr"] is fr and en[V].eq(0.0).all()  # input sample left untouched
    with pytest.raises(ValueError):
        rescore_sample({"en": en.assign(**{config.ID_COL: [12, 77]}), "fr": fr}, teacher, path=path)


@pytest.mark.parametrize("n_models", [1, 3])
def test_averaged_regressor(n_models: int) -> None:
    """The average of constant regressors is their mean."""
    class _Const:
        def __init__(self, c: float) -> None:
            self.c = c

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), self.c)

    avg = AveragedRegressor([_Const(float(i)) for i in range(n_models)])
    np.testing.assert_allclose(avg.predict(np.zeros((4, 2))), np.mean(range(n_models)))


def test_bridge_v2_preset_and_weighted_average() -> None:
    """The tuned preset only overrides arousal LightGBM; a weighted average honours its weights."""
    from hparis.bridge_v2 import PRESETS

    tuned = BridgeV2(**PRESETS["tuned"], n_jobs=1)
    assert tuned._lgbm(A).get_params()["n_estimators"] == 2000
    assert tuned._lgbm(V).get_params() == BridgeV2(n_jobs=1)._lgbm(V).get_params()

    class _Const:
        def __init__(self, v: float) -> None:
            self.v = v

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), self.v)

    x = np.zeros((3, 1))
    np.testing.assert_allclose(AveragedRegressor([_Const(0.0), _Const(1.0)], [0.3, 0.7]).predict(x), 0.7)
    old = AveragedRegressor([_Const(0.0), _Const(1.0)])
    del old.weights  # as unpickled from a model saved before weights existed
    np.testing.assert_allclose(old.predict(x), 0.5)
