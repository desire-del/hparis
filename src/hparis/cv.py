# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Cross-validation folds that mirror the official train/test split.

The audit (docs/DATA_AUDIT.md) shows that the organisers split by *exact text*: 21.5% of
train rows are duplicated texts, yet no test text appears in train. A plain KFold would put
copies of the same text in train and validation folds and give an optimistic CV score.
Here, every copy of a text goes to the same fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis import config


def make_folds(
    text: pd.Series, n_splits: int = config.N_FOLDS, seed: int = config.SEED
) -> np.ndarray:
    """Return one fold id (0..n_splits-1) per row; identical texts share a fold.

    Groups are placed largest first, each into the fold with the fewest rows so far
    (random order among groups of equal size), which keeps folds balanced despite
    boilerplate texts repeated tens of thousands of times.
    """
    codes, uniques = pd.factorize(text.fillna(""))
    sizes = np.bincount(codes, minlength=len(uniques))
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(uniques)), -sizes))  # size desc, random tie-break

    group_fold = np.empty(len(uniques), dtype=np.int8)
    load = [0] * n_splits
    for g in order:
        k = min(range(n_splits), key=load.__getitem__)
        group_fold[g] = k
        load[k] += sizes[g]
    return group_fold[codes]
