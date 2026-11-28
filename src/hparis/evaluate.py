# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Metrics and calibration.

The leaderboard metric is Lin's concordance correlation coefficient (CCC):

    CCC = 2 rho s_y s_p / (s_y^2 + s_p^2 + (m_y - m_p)^2) = rho * C_b

where C_b = 2 / (v + 1/v + u^2), v = s_p / s_y and u = (m_p - m_y) / sqrt(s_y s_p).
A prediction must rank well (rho) AND have the right mean and spread (C_b).
`ccc_parts` returns the decomposition, to see which of the two limits a model.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

AXES = ["valence", "arousal"]


def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's concordance correlation coefficient (population moments)."""
    return ccc_parts(y_true, y_pred)["ccc"]


def ccc_parts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """CCC and its decomposition: rho (ranking), v (spread ratio), u (mean shift), c_b."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    my, mp, sy, sp = y.mean(), p.mean(), y.std(), p.std()
    if sy == 0 or sp == 0:
        return {"ccc": 0.0, "rho": 0.0, "v": np.nan, "u": np.nan, "c_b": 0.0}
    rho = float(np.mean((y - my) * (p - mp)) / (sy * sp))
    v, u = sp / sy, (mp - my) / np.sqrt(sy * sp)
    c_b = 2.0 / (v + 1.0 / v + u * u)
    return {"ccc": rho * c_b, "rho": rho, "v": float(v), "u": float(u), "c_b": float(c_b)}


def calibrate(pred: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Affine map of `pred` to the given mean and standard deviation (keeps the ranking).

    Used to give several candidate scores the *same* scale, so that their leaderboard
    CCC differs only through the ranking (rho).
    """
    p = np.asarray(pred, dtype=float)
    return mean + std * (p - p.mean()) / p.std()


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for i, name in enumerate(AXES):
        out[f"{name}_ccc"] = ccc(y_true[:, i], y_pred[:, i])
        out[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"{name}_r2"] = float(r2_score(y_true[:, i], y_pred[:, i]))
    out["mean_ccc"] = (out["valence_ccc"] + out["arousal_ccc"]) / 2
    out["mean_rmse"] = (out["valence_rmse"] + out["arousal_rmse"]) / 2
    return out
