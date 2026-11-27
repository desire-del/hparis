"""Metrics. TODO(team): align with the official hackathon metric."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for i, name in enumerate(["valence", "arousal"]):
        out[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"{name}_r2"] = float(r2_score(y_true[:, i], y_pred[:, i]))
    out["mean_rmse"] = (out["valence_rmse"] + out["arousal_rmse"]) / 2
    return out
