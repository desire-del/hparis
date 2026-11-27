# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.columns and hparis.groups, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis.columns import allowed_numeric_columns, excluded_columns
from hparis.groups import group_folds, sitting_groups


@pytest.fixture
def toy() -> pd.DataFrame:
    """400 fake speeches with parliament, date, NRC, reaction and GloVe columns."""
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame({
        "id": np.arange(n),
        "clean_text": [f"speech {i}" for i in range(n)],
        "date": rng.choice(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], n),
        "source": rng.choice(["senat", "uk_commons"], n),
        "nrc_V_mean": rng.normal(0.56, 0.06, n),
        "native_applause_cue": (rng.random(n) < 0.1).astype(int),
        "glove_mean_00": rng.random(n),
    })


def test_column_audit_excludes_glove_and_reactions(toy):
    """GloVe and audience reactions are never model inputs; NRC is."""
    assert {"glove_mean_00", "native_applause_cue"} <= set(excluded_columns(toy))
    allowed = allowed_numeric_columns(toy)
    assert "nrc_V_mean" in allowed and "glove_mean_00" not in allowed and "id" not in allowed


def test_folds_never_split_a_sitting(toy):
    """No (parliament, date) group is on both sides of a fold."""
    groups = sitting_groups(toy)
    for tr, va in group_folds(toy, n_splits=3):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])
