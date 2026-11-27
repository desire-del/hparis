# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
import numpy as np
import pandas as pd

from hparis.data import feature_columns
from hparis.evaluate import score
from hparis.features import build_features
from hparis.models import get_model


def _toy():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "clean_text": ["a", "b", "c", "d"],
        "date": ["2020-01-01"] * 4,
        "source": ["fr", "uk", "fr", "uk"],
        "f1": [0.1, 0.2, 0.3, 0.4],
    })


def test_pipeline_runs():
    df = build_features(_toy())
    cols = feature_columns(df)
    assert "f1" in cols and "clean_text" not in cols
    y = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]])
    m = get_model("ridge").fit(df[cols].to_numpy(), y)
    assert m.predict(df[cols].to_numpy()).shape == (4, 2)


def test_score_keys():
    y = np.random.rand(10, 2)
    assert {"valence_rmse", "arousal_rmse", "mean_rmse"} <= score(y, y).keys()
