# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the denoising student (no data file needed)."""
import numpy as np
import pandas as pd

from hparis import config
from hparis.student import StudentModel, english_mask, is_reaction, student_columns
from hparis.student_fit import blend, build_teacher, zscore

V, A = config.TARGETS
FAST = {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 10,
        "verbose": -1, "n_jobs": 1, "random_state": config.SEED}


def _frame(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    src = rng.choice(["assemblee", "senat", "uk_commons", "us_congress"], n)
    en = np.isin(src, ["uk_commons", "us_congress"])
    df = pd.DataFrame({
        "id": np.arange(n), "source": src, "date": rng.choice(["d1", "d2", "d3"], n),
        # English speeches are shorter on average: only the within-language z is comparable.
        "log_n_words": rng.normal(5.0, 1.0, n) - 1.0 * en,
        "exclamation_density": rng.exponential(0.01, n),
        "nrc_V_mean": rng.normal(0.5, 0.1, n), "nrc_A_mean": rng.normal(0.5, 0.1, n),
        "glove_mean_0": rng.normal(size=n), "native_applause_cue": rng.integers(0, 2, n),
        "ctx_high_arousal_fraction": rng.random(n), "en_thanks_density": rng.random(n),
    })
    teacher = pd.DataFrame({V: 3 * df["nrc_V_mean"] + rng.normal(0, 0.05, n),
                            A: 2 * df["nrc_A_mean"] + df["log_n_words"] / 10})
    return df, teacher


def test_columns_exclude_reactions_and_duplicates():
    df, _ = _frame(10)
    surface, other = student_columns(list(df.columns))
    assert surface == ["log_n_words", "exclamation_density"]
    assert "native_applause_cue" not in other and "ctx_high_arousal_fraction" not in other
    assert {"nrc_V_mean", "glove_mean_0", "en_thanks_density"} <= set(other)
    assert is_reaction("native_laughter_cue") and not is_reaction("nrc_A_mean")


def test_surface_columns_standardised_within_language():
    df, teacher = _frame()
    model = StudentModel(params=FAST).fit(df, teacher)
    x = model.design_matrix(df)
    col = model.feature_names.index("log_n_words_zlang")
    en = english_mask(df)
    for mask in (en, ~en):
        assert abs(x[mask, col].mean()) < 1e-4 and abs(x[mask, col].std() - 1) < 0.01
    assert model.feature_names[-1] == "is_english" and x[:, -1].sum() == en.sum()


def test_fit_predict_save_load_roundtrip(tmp_path):
    df, teacher = _frame()
    model = StudentModel(params=FAST).fit(df, teacher)
    pred = model.predict(df)
    assert list(pred.columns) == config.TARGETS and pred.notna().all().all()
    assert pred.stack().between(0, 1).all()
    assert np.corrcoef(model.predict_raw(df)[V], teacher[V])[0, 1] > 0.9
    model.save(tmp_path / "s.joblib")
    again = StudentModel.load(tmp_path / "s.joblib")
    pd.testing.assert_frame_equal(again.predict(df), pred)
    # Batch independence: scoring a slice gives the same values as scoring everything.
    pd.testing.assert_frame_equal(model.predict(df.iloc[:50]), pred.iloc[:50])
    assert len(model.importance(V, top=3)) == 3


def test_teacher_and_blend():
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({f"{m}_{t}": rng.random(200) for m in ("v5", "v6", "v7")
                        for t in config.TARGETS})
    teacher = build_teacher(raw)
    assert np.allclose(teacher.mean(), 0) and np.allclose(teacher.std(ddof=0), 1)
    df, tgt = _frame(200)
    model = StudentModel(params=FAST).fit(df, tgt)
    student = model.predict_z(df)
    only_teacher = blend(model, teacher, student, 0.0)
    assert np.isclose(np.corrcoef(only_teacher[V], teacher[V])[0, 1], 1.0)
    only_student = blend(model, teacher, student, 1.0)
    assert np.allclose(only_student[V], model.predict(df)[V])
    assert np.allclose(zscore([1.0, 2.0, 3.0]), [-1.2247, 0.0, 1.2247], atol=1e-4)
