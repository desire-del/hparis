# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for the CCC and the calibration (hparis.evaluate)."""
import numpy as np
import pytest

from hparis.evaluate import calibrate, ccc, ccc_parts, score


def test_ccc_perfect_and_constant():
    y = np.random.default_rng(0).normal(0.5, 0.1, 1000)
    assert ccc(y, y) == pytest.approx(1.0)
    assert ccc(y, np.full_like(y, 0.5)) == 0.0


def test_ccc_penalises_shift_and_spread_but_not_rho():
    y = np.random.default_rng(1).normal(0.5, 0.1, 5000)
    shifted, squeezed = y + 0.1, 0.5 + (y - 0.5) * 0.5
    assert ccc_parts(y, shifted)["rho"] == pytest.approx(1.0)
    assert ccc(y, shifted) == pytest.approx(2 / 3, abs=0.01)    # shift of 1 sd -> x 2/3
    assert ccc(y, squeezed) == pytest.approx(0.8, abs=0.01)     # half the spread -> x 0.8


def test_ccc_matches_formula():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, 2000)
    p = 0.6 * y + rng.normal(0.3, 0.8, 2000)
    expected = 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    assert ccc(y, p) == pytest.approx(expected)


def test_calibrate_sets_moments_and_keeps_order():
    p = np.array([3.0, 1.0, 2.0, 10.0])
    c = calibrate(p, mean=0.5, std=0.05)
    assert c.mean() == pytest.approx(0.5) and c.std() == pytest.approx(0.05)
    assert np.array_equal(np.argsort(c), np.argsort(p))


def test_score_reports_ccc():
    y = np.random.default_rng(3).random((50, 2))
    out = score(y, y)
    assert out["mean_ccc"] == pytest.approx(1.0) and "mean_rmse" in out
