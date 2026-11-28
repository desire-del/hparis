# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.groups, on synthetic data."""
import numpy as np
import pandas as pd

from hparis.groups import group_folds, sitting_groups


def test_folds_never_split_a_sitting():
    """No (parliament, date) group is on both sides of a fold."""
    rng = np.random.default_rng(0)
    n = 400
    toy = pd.DataFrame({
        "date": rng.choice(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], n),
        "source": rng.choice(["senat", "uk_commons"], n),
    })
    groups = sitting_groups(toy)
    for tr, va in group_folds(toy, n_splits=3):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])
