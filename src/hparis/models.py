# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Model zoo. Each entry returns an sklearn-compatible multi-output regressor."""
from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hparis.config import SEED


def get_model(name: str):
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "lgbm":
        from lightgbm import LGBMRegressor

        return MultiOutputRegressor(
            LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63,
                          random_state=SEED, verbose=-1)
        )
    raise ValueError(f"Unknown model: {name}")
