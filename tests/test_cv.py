# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
import numpy as np
import pandas as pd

from hparis.cv import make_folds


def test_same_text_same_fold_and_balanced():
    text = pd.Series(["boilerplate"] * 40 + ["other"] * 20 + [f"t{i}" for i in range(140)])
    folds = make_folds(text, n_splits=5, seed=0)
    assert set(folds) == set(range(5))
    assert pd.Series(folds).groupby(text).nunique().max() == 1
    assert np.bincount(folds).max() - np.bincount(folds).min() <= 1


def test_deterministic():
    text = pd.Series([f"t{i % 37}" for i in range(500)])
    assert (make_folds(text, seed=1) == make_folds(text, seed=1)).all()
