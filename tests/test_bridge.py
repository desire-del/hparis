# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.bridge, on synthetic data."""
import numpy as np
import pandas as pd

from hparis import config
from hparis.bridge import (
    FrenchBridge,
    arousal_bridge_columns,
    bridge_columns,
    valence_bridge_columns,
)


def test_bridge_columns_keep_translation_families_and_drop_reactions():
    """Only nrc_/glove_mean_/en_/ctx_ columns, never audience-reaction cues."""
    cols = ["nrc_V_mean", "glove_mean_00", "en_thanks_density", "ctx_x", "native_applause_cue",
            "log_n_words", "clean_text"]
    assert bridge_columns(cols) == ["nrc_V_mean", "glove_mean_00", "en_thanks_density", "ctx_x"]


def test_axis_bridge_columns_separate_axes_and_drop_glove_and_duplicates():
    """Axis-specific selectors exclude glove_mean_*, duplicates and reaction cues."""
    cols = [
        "nrc_V_mean", "nrc_A_mean", "glove_mean_00", "en_thanks_density",
        "en_intensifier_density", "ctx_high_arousal_fraction", "ctx_emotional_run_mean",
        "native_positive_frame_density", "native_exclamation_sentence_fraction",
        "native_applause_cue",
    ]
    val = valence_bridge_columns(cols)
    aro = arousal_bridge_columns(cols)
    assert "nrc_V_mean" in val and "en_thanks_density" in val
    assert "nrc_A_mean" not in val and "glove_mean_00" not in val
    assert "nrc_A_mean" in aro and "en_intensifier_density" in aro
    assert "ctx_high_arousal_fraction" not in aro and "glove_mean_00" not in aro
    assert "native_applause_cue" not in val and "native_applause_cue" not in aro


def test_bridge_learns_teacher_and_shrinks_spread():
    """High fidelity on a learnable teacher; predictions spread at most like the teacher."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "nrc_V_mean": rng.normal(size=n), "glove_mean_00": rng.normal(size=n),
        "date": rng.choice([f"2020-01-{d:02d}" for d in range(1, 21)], n), "source": "uk_commons",
    })
    teacher = {t: pd.Series(2 * df["nrc_V_mean"] + 0.3 * rng.normal(size=n)) for t in config.TARGETS}
    bridge = FrenchBridge().fit(df, teacher)
    pred = bridge.predict(df)
    for t in config.TARGETS:
        assert bridge.fidelity[t] > 0.8
        assert pred[t].std() <= teacher[t].std() * 1.01


def test_bridge_axis_columns_and_unsupervised_domain_adaptation():
    """Axis-specific columns, domain weights and zscore alignment run cleanly."""
    rng = np.random.default_rng(1)
    n = 300
    df_en = pd.DataFrame({
        "nrc_V_mean": rng.normal(0.0, 1.0, n),
        "nrc_A_mean": rng.normal(0.0, 1.0, n),
        "en_thanks_density": rng.normal(size=n),
        "en_intensifier_density": rng.normal(size=n),
        "date": rng.choice([f"2020-02-{d:02d}" for d in range(1, 15)], n),
        "source": "uk_commons",
    })
    df_fr = pd.DataFrame({
        "nrc_V_mean": rng.normal(0.5, 1.5, n),
        "nrc_A_mean": rng.normal(-0.5, 1.5, n),
        "en_thanks_density": rng.normal(size=n),
        "en_intensifier_density": rng.normal(size=n),
        "source": "assemblee",
    })
    teacher = {
        config.TARGETS[0]: pd.Series(df_en["nrc_V_mean"] + 0.2 * rng.normal(size=n)),
        config.TARGETS[1]: pd.Series(df_en["nrc_A_mean"] + 0.2 * rng.normal(size=n)),
    }
    bridge = FrenchBridge(domain_weight=True, domain_align="zscore").fit(
        df_en, teacher, df_fr=df_fr,
    )
    pred = bridge.predict(df_fr)
    assert pred.shape == (n, 2)
    assert np.isfinite(pred.to_numpy()).all()
    assert "nrc_A_mean" not in bridge.feature_cols_by_target[config.TARGETS[0]]
    assert "nrc_V_mean" not in bridge.feature_cols_by_target[config.TARGETS[1]]


def test_bridge_arousal_blend_handles_nans_and_pickles(tmp_path):
    """Arousal Ridge+LGBM blend tolerates missing values and round-trips through joblib."""
    import joblib

    from hparis.bridge import _RidgeLGBBlend

    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({
        "nrc_V_mean": rng.normal(size=n),
        "nrc_A_mean": np.where(rng.random(n) < 0.05, np.nan, rng.normal(size=n)),
        "date": rng.choice([f"2020-03-{d:02d}" for d in range(1, 15)], n),
        "source": "uk_commons",
    })
    teacher = {
        config.TARGETS[0]: pd.Series(1.5 * df["nrc_V_mean"] + 0.2 * rng.normal(size=n)),
        config.TARGETS[1]: pd.Series(np.nan_to_num(df["nrc_A_mean"]) + 0.2 * rng.normal(size=n)),
    }
    bridge = FrenchBridge().fit(df, teacher)
    assert isinstance(bridge.models[config.TARGETS[1]], _RidgeLGBBlend)
    out_file = tmp_path / "bridge.joblib"
    joblib.dump(bridge, out_file)
    loaded = joblib.load(out_file)
    pred = loaded.predict(df)
    assert pred.shape == (n, 2)
    assert np.isfinite(pred.to_numpy()).all()
