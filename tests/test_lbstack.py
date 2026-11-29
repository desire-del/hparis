# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Leaderboard-consistent stacking and moment calibration (src/hparis/lbstack.py)."""
import numpy as np
import pytest

from hparis.lbstack import implied_rho, scale_factor, solve_moments, stack


def ccc(y, p):
    return 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def test_stack_reaches_the_predicted_correlation_from_ccc_only():
    rng = np.random.default_rng(0)
    n = 200_000
    y = rng.normal(size=n)
    shared = rng.normal(size=n)
    z = np.column_stack([0.5 * y + shared + rng.normal(size=n),
                         0.4 * y + 0.8 * shared + rng.normal(size=n),
                         0.3 * y + rng.normal(size=n)])
    # every candidate on the same (wrong) calibration -> CCC = C_b * rho
    cal = lambda x: 0.4 + 0.05 * (x - x.mean()) / x.std()
    target = 0.5 + 0.08 * y
    scores = np.array([ccc(target, cal(z[:, k])) for k in range(3)])
    s, expected_rho, _ = stack(z, scores)
    cb = scale_factor(0.05, 0.4, 0.08, 0.5)
    assert abs(ccc(target, cal(s)) - expected_rho) < 0.01           # in CCC units
    assert abs(np.corrcoef(s, y)[0, 1] - expected_rho / cb) < 0.01   # in rho units
    assert ccc(target, cal(s)) > scores.max()


def test_solve_moments_recovers_target_mean_and_std():
    rng = np.random.default_rng(1)
    n = 300_000
    y = 0.51 + 0.065 * rng.normal(size=n)
    x = (y - y.mean()) / y.std() * 0.6 + 0.8 * rng.normal(size=n)
    x = (x - x.mean()) / x.std()
    m1, s1, s2, delta = 0.459, 0.0566, 0.1132, 0.05
    c1 = ccc(y, m1 + s1 * x)
    c2 = ccc(y, m1 + s2 * x)
    c3 = ccc(y, m1 + delta + s1 * x)
    sol = solve_moments(s1, m1, c1, s2, c2, delta, c3)
    assert sol["mu_y"] == pytest.approx(y.mean(), abs=1e-3)
    assert sol["sigma_y"] == pytest.approx(y.std(), abs=1e-3)
    assert sol["rho"] == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-3)


def test_implied_rho_recovers_the_unknown_candidate():
    rng = np.random.default_rng(2)
    n = 200_000
    y = rng.normal(size=n)
    z = np.column_stack([0.6 * y + rng.normal(size=n), 0.3 * y + rng.normal(size=n),
                         0.45 * y + 0.5 * rng.normal(size=n) + 0.3 * rng.normal(size=n)])
    true = np.array([np.corrcoef(y, z[:, k])[0, 1] for k in range(3)])
    prior = true.copy()
    prior[2] = 0.2                                   # wrong guess for the new candidate
    s, _, w = stack(z, prior)
    measured = np.corrcoef(y, s)[0, 1]
    assert implied_rho(z, true, w, measured, 2) == pytest.approx(true[2], abs=1e-3)
