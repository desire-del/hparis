# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.compare, purely on synthetic in-memory data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.compare import CONTROLS, ITALY, adjust, compare

VALENCE, AROUSAL = config.TARGETS


@pytest.fixture
def confounded_df() -> pd.DataFrame:
    """Synthetic speeches where parliament differences come purely from length and coverage."""
    rng = np.random.default_rng(7)
    rows = []
    specs = [
        ("assemblee", 2020, 30, 3.0, 0.25),
        ("assemblee", 2021, 10, 3.0, 0.25),
        ("uk_commons", 2020, 30, 5.0, 0.45),
        (ITALY, 2020, 25, 4.0, 0.35),
    ]
    for parl, year, n, mean_len, mean_cov in specs:
        log_len = rng.normal(mean_len, 0.4, n)
        cov = np.clip(rng.normal(mean_cov, 0.05, n), 0.05, 0.95)
        valence = 0.40 + 0.03 * log_len + 0.20 * cov
        arousal = 0.35 + 0.02 * log_len - 0.10 * cov
        for i in range(n):
            rows.append({
                "parliament": parl,
                "year": year,
                "log_n_words": float(log_len[i]),
                "nrc_word_coverage": float(cov[i]),
                VALENCE: float(valence[i]),
                AROUSAL: float(arousal[i]),
            })
    return pd.DataFrame(rows)


def test_adjust_preserves_grand_mean_and_removes_control_slope(confounded_df):
    """adjust keeps the overall mean and removes linear dependence on length and coverage.

    In this fixture the score is an exact linear function of the controls, so once they
    are removed the adjusted score is constant (equal to the grand mean).
    """
    adj = adjust(confounded_df, VALENCE)
    assert adj.mean() == pytest.approx(confounded_df[VALENCE].mean(), abs=1e-12)
    assert adj.std() < 1e-10
    assert set(CONTROLS) <= set(confounded_df.columns)


def test_adjust_removes_confounded_parliament_gap(confounded_df):
    """Two parliaments differing only in length and coverage get equal adjusted means."""
    raw_means = confounded_df.groupby("parliament")[VALENCE].mean()
    assert abs(raw_means["uk_commons"] - raw_means["assemblee"]) > 0.08

    adj = adjust(confounded_df, VALENCE)
    adj_means = adj.groupby(confounded_df["parliament"]).mean()
    assert adj_means["uk_commons"] == pytest.approx(adj_means["assemblee"], abs=1e-10)
    assert adj_means[ITALY] == pytest.approx(adj_means["assemblee"], abs=1e-10)


def test_compare_table_columns_and_immutability(confounded_df):
    """compare returns the expected summary columns without mutating the input DataFrame."""
    original_cols = list(confounded_df.columns)
    table, _ = compare(confounded_df)

    assert list(confounded_df.columns) == original_cols
    assert list(table.columns) == [
        "n",
        "valence_raw",
        "valence_adj",
        "arousal_raw",
        "arousal_adj",
        "mean_words",
        "nrc_coverage",
    ]
    assert set(table.index) == {"assemblee", "uk_commons", ITALY}
    assert table.loc["uk_commons", "valence_adj"] == pytest.approx(
        table.loc["assemblee", "valence_adj"], abs=1e-10
    )
    expected_words = float(
        np.expm1(confounded_df.loc[confounded_df["parliament"] == ITALY, "log_n_words"]).mean()
    )
    assert table.loc[ITALY, "mean_words"] == pytest.approx(expected_words)


def test_compare_yearly_series_filters_small_cells(confounded_df):
    """Yearly series keeps only (parliament, year) cells with at least 20 speeches."""
    _, series = compare(confounded_df)

    assert 2020 in series["assemblee"]
    assert 2021 not in series["assemblee"]
    assert 2020 in series["uk_commons"]
    assert 2020 in series[ITALY]
    cell = series[ITALY][2020]
    assert set(cell) == {"valence", "arousal", "n"}
    assert cell["n"] == 25
