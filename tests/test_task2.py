# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 statistics: exactness of the decompositions on synthetic data."""
import numpy as np

from hparis.task2 import stats
from hparis.task2.topics import clean_excerpt


def test_shift_share_is_exact_and_symmetric():
    rng = np.random.default_rng(0)
    n = 5000
    topic = rng.integers(0, 6, n)
    period = rng.integers(0, 2, n)
    y = rng.normal(size=n) + topic * 0.3 + period * 0.1
    r = stats.shift_share(topic, y, period, 0, 1)
    raw = y[period == 1].mean() - y[period == 0].mean()
    assert abs(r["total"] - raw) < 1e-9
    assert abs(r["composition"] + r["within"] - raw) < 1e-9
    back = stats.shift_share(topic, y, period, 1, 0)
    assert abs(back["composition"] + r["composition"]) < 1e-9


def test_pure_composition_change_has_no_within_effect():
    topic = np.array([0] * 80 + [1] * 20 + [0] * 20 + [1] * 80)
    period = np.array([0] * 100 + [1] * 100)
    y = np.where(topic == 1, 1.0, 0.0)
    r = stats.shift_share(topic, y, period, 0, 1)
    assert abs(r["within"]) < 1e-12 and abs(r["composition"] - 0.6) < 1e-12


def test_additive_components_rebuild_prediction():
    rng = np.random.default_rng(1)
    n = 3000
    groups = {"a": (rng.integers(0, 5, n), 5), "b": (rng.integers(0, 3, n), 3)}
    y = groups["a"][0] * 0.5 - groups["b"][0] * 0.2 + rng.normal(scale=0.1, size=n)
    m = stats.AdditiveContext({"a": 1e-6, "b": 1e-6}).fit(groups, y)
    comp = m.components(groups)
    assert np.allclose(m.intercept_ + comp.sum(1), m.predict(groups))
    assert np.allclose(comp.mean(0), 0, atol=1e-9)
    assert stats.r2(y, m.predict(groups)) > 0.95


def test_excerpt_masks_names():
    assert "[X]" in clean_excerpt("La parole est à M. Dupont Martin, pour le groupe.")
