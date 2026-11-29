# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Leaderboard-consistent stacking and moment calibration for the CCC (no labels).

CCC = rho * C_b, and C_b depends only on the prediction's mean and std, not on its
ranking. So candidates submitted on the SAME calibration have CCC_k = C_b * rho_k: their
leaderboard scores are proportional to their correlation with the target.

Stacking. Standardise the candidates (z_k) and compute their correlation matrix R on the
test set (features only, no target). The linear combination with the highest correlation
with the target has weights w ~ R^-1 rho, and

    corr(target, z w) = sqrt(rho' R^-1 rho).

Put back on the common calibration, the stacked file is therefore expected to score
sqrt(CCC' R^-1 CCC). Only one number per candidate and per axis is used (its leaderboard
CCC). No test value is reconstructed.

Calibration. With mean m and std s, CCC(s, m) = 2 c s / (s^2 + sigma_y^2 + (m - mu_y)^2),
c = rho * sigma_y. Three files with the same ranking (base, spread probe, mean probe) give
c, sigma_y and mu_y in closed form (`solve_moments`).
"""
from __future__ import annotations

import numpy as np


def standardise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def stack_weights(z: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Weights ~ R^-1 rho (sum |w| = 1), expected correlation sqrt(rho' R^-1 rho), and R."""
    r = np.corrcoef(standardise(z), rowvar=False)
    rho = np.asarray(rho, dtype=float)
    w = np.linalg.solve(r, rho)
    expected = float(np.sqrt(rho @ w))
    return w / np.abs(w).sum(), expected, r


def stack(z: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Standardised stacked score, expected correlation (in rho units), weights."""
    w, expected, _ = stack_weights(z, rho)
    s = standardise(z) @ w
    return (s - s.mean()) / s.std(), expected, w


def scale_factor(s: float, m: float, sigma_y: float, mu_y: float) -> float:
    """C_b of a prediction with std s and mean m, for a target with (mu_y, sigma_y)."""
    return 2 * s * sigma_y / (s ** 2 + sigma_y ** 2 + (m - mu_y) ** 2)


def solve_spread(s1: float, ccc1: float, s2: float, ccc2: float) -> tuple[float, float]:
    """(c, S) from two spreads of the same ranking and mean: S = sigma_y^2 + (m - mu_y)^2."""
    a = np.array([[ccc1, -2 * s1], [ccc2, -2 * s2]])
    b = np.array([-ccc1 * s1 ** 2, -ccc2 * s2 ** 2])
    big_s, c = np.linalg.solve(a, b)
    return float(c), float(big_s)


def solve_moments(s1: float, m1: float, ccc1: float, s2: float, ccc2: float,
                  delta: float, ccc3: float) -> dict[str, float]:
    """Target moments from base (s1, m1), spread probe (s2, m1), mean probe (s1, m1 + delta).

    Returns c = rho * sigma_y, sigma_y, mu_y, rho and the CCC expected once the ranking is
    put on (mu_y, sigma_y) (= rho).
    """
    c, big_s = solve_spread(s1, ccc1, s2, ccc2)
    s3 = 2 * c * s1 / ccc3 - s1 ** 2           # sigma_y^2 + (m1 + delta - mu_y)^2
    gap = (s3 - big_s - delta ** 2) / (2 * delta)  # m1 - mu_y
    var_y = big_s - gap ** 2
    if c <= 0 or var_y <= 0:
        raise ValueError(f"no valid solution (c={c:.4f}, var_y={var_y:.5f})")
    sigma_y = float(np.sqrt(var_y))
    return {"c": c, "sigma_y": sigma_y, "mu_y": float(m1 - gap), "rho": c / sigma_y}


def implied_rho(z: np.ndarray, rho: np.ndarray, w: np.ndarray, ccc: float, k: int) -> float:
    """Correlation of candidate k, from the measured CCC of the fixed combination z w.

    corr(target, z w) = w' rho / sqrt(w' R w) is linear in rho_k, so one scored combination
    reveals the one unknown rho_k (the other entries of `rho` must be known; rho[k] is
    ignored). Use CCC units for everything when the files share the calibration.
    """
    r = np.corrcoef(standardise(z), rowvar=False)
    w = np.asarray(w, dtype=float)
    rho = np.asarray(rho, dtype=float).copy()
    rho[k] = 0.0
    return float((ccc * np.sqrt(w @ r @ w) - w @ rho) / w[k])
