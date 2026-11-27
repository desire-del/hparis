# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Leak-free cross-validation folds grouped by sitting.

The data has no speaker or debate id, so a sitting is approximated by (parliament, date).
Two speeches from the same sitting are never split between train and validation, which
a random row-level KFold would do.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hparis import config


def sitting_groups(df: pd.DataFrame) -> pd.Series:
    """Group label "source|date" for every row."""
    return df["source"].astype(str) + "|" + df["date"].astype(str)


def group_folds(
    df: pd.DataFrame, n_splits: int = config.N_FOLDS
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, valid_idx) from a shuffled GroupKFold seeded with config.SEED."""
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    yield from splitter.split(df, groups=sitting_groups(df))
