# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.distant, purely on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.distant import DistantCombo, DistantStudent, pseudo_labels_and_weights
from hparis.ensemble import EnsembleScorer
from hparis.unsup_predict import CHOICES, needed_columns


class FakeEmoBank:
    """Deterministic stub returning (n, 2) valence/arousal scores."""

    def predict(self, texts: pd.Series) -> np.ndarray:
        lengths = np.array([len(t) for t in texts], dtype=float)
        words = np.array([len(t.split()) for t in texts], dtype=float)
        return np.column_stack([2.5 + 0.04 * lengths, 2.0 + 0.15 * words])


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """160 synthetic EN/FR speeches with allowed numeric, GloVe and reaction columns."""
    rng = np.random.default_rng(7)
    n = 160
    sources = np.array(["uk_commons", "us_congress", "assemblee", "senat"] * (n // 4))
    en_texts = [
        "good progress and cooperation today",
        "bad crisis and failure in debate",
        "calm measured session in parliament",
        "great thanks for this positive bill",
    ]
    fr_texts = [
        "joie merci solidarite et progres",
        "crise grave erreur et conflit",
        "calme debat parlementaire ordinaire",
        "liberte sante et bonne proposition",
    ]
    texts = [
        en_texts[i % len(en_texts)] if s in {"uk_commons", "us_congress"}
        else fr_texts[i % len(fr_texts)]
        for i, s in enumerate(sources)
    ]
    hits = rng.integers(1, 40, n)
    return pd.DataFrame({
        config.ID_COL: np.arange(n),
        config.TEXT_COL: texts,
        "source": sources,
        "date": [f"2020-01-{(i % 8) + 1:02d}" for i in range(n)],
        "nrc_hit_count_log": np.log1p(hits),
        "nrc_V_mean": rng.normal(0.56, 0.06, n),
        "nrc_V_std": np.full(n, 0.12),
        "nrc_A_mean": rng.normal(0.46, 0.05, n),
        "nrc_A_std": np.full(n, 0.10),
        "log_n_words": np.log1p([len(t.split()) for t in texts]),
        "glove_mean_0": rng.normal(0.0, 1.0, n),
        "native_applause_cue": rng.integers(0, 2, n),
    })


@pytest.fixture
def teacher(synthetic_df: pd.DataFrame) -> EnsembleScorer:
    """Teacher ensemble fitted on synthetic speeches."""
    warriner_df = pd.DataFrame(
        {"valence": [8.0, 2.0, 6.0, 8.5], "arousal": [7.0, 7.5, 3.0, 6.0]},
        index=["good", "bad", "calm", "great"],
    )
    fan_df = pd.DataFrame(
        {"valence": [8.0, 2.0, 5.5, 7.5], "arousal": [6.5, 7.0, 3.5, 6.0]},
        index=["joie", "crise", "calme", "liberte"],
    )
    return EnsembleScorer(
        emobank_model=FakeEmoBank(),
        warriner=LexiconScorer(warriner_df, "warriner"),
        fan=LexiconScorer(fan_df, "fan"),
    ).fit(synthetic_df)


def test_pseudo_labels_and_weights_balanced_per_source(teacher, synthetic_df):
    """Pseudo-targets stay in [0, 1] and confidence weights average ~1 per parliament."""
    y_pseudo, weights = pseudo_labels_and_weights(teacher, synthetic_df)
    assert list(y_pseudo.columns) == config.TARGETS
    assert ((y_pseudo >= 0.0) & (y_pseudo <= 1.0)).all().all()
    for target in config.TARGETS:
        w = weights[target]
        assert len(w) == len(synthetic_df)
        assert np.all(w >= 0.05) and np.all(np.isfinite(w))
        for src in synthetic_df["source"].unique():
            mean_w = w[(synthetic_df["source"] == src).to_numpy()].mean()
            assert 0.85 <= mean_w <= 1.15


def test_student_fit_predict_save_load_and_column_audit(teacher, synthetic_df, tmp_path):
    """Student excludes GloVe/reactions, predicts in [0, 1], and round-trips via joblib."""
    student = DistantStudent(min_df=1, max_df=1.0, max_features=500).fit(synthetic_df, teacher)
    assert "glove_mean_0" not in student.numeric_cols
    assert "native_applause_cue" not in student.numeric_cols
    assert "log_n_words" in student.numeric_cols

    pred = student.predict(synthetic_df)
    assert list(pred.columns) == config.TARGETS
    assert pred.notna().all().all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all().all()

    path = tmp_path / "student.joblib"
    student.save(path)
    reloaded = DistantStudent.load(path)
    pd.testing.assert_frame_equal(pred, reloaded.predict(synthetic_df))


def test_student_predict_on_text_only_benchmark(teacher, synthetic_df):
    """Student still produces finite [0, 1] scores when numeric columns are absent."""
    student = DistantStudent(min_df=1, max_df=1.0, max_features=500).fit(synthetic_df, teacher)
    text_only = pd.DataFrame({config.TEXT_COL: ["good progress", "crise grave"]})
    pred = student.predict(text_only)
    assert list(pred.columns) == config.TARGETS
    assert pred.notna().all().all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all().all()


def test_distant_combo_averages_teacher_and_student(teacher, synthetic_df):
    """DistantCombo returns the 50/50 average of teacher and student predictions."""
    student = DistantStudent(min_df=1, max_df=1.0, max_features=500).fit(synthetic_df, teacher)
    combo = DistantCombo(teacher=teacher, student=student, student_weight=0.5)
    expected = 0.5 * teacher.predict(synthetic_df) + 0.5 * student.predict(synthetic_df)
    pd.testing.assert_frame_equal(combo.predict(synthetic_df), expected)
    assert "distant" in CHOICES and "distant_combo" in CHOICES
    assert "glove_mean_0" not in needed_columns("distant", student)
