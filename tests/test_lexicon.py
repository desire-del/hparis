# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.lexicon, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.lexicon import NRCBaseline, NRCShrinkage

VALENCE = config.TARGETS[0]


@pytest.fixture
def toy() -> pd.DataFrame:
    """400 fake speeches, 2 parliaments, NRC-like columns."""
    rng = np.random.default_rng(0)
    n = 400
    hits = rng.integers(0, 60, n)
    return pd.DataFrame({
        "source": rng.choice(["senat", "uk_commons"], n),
        "nrc_hit_count_log": np.log1p(hits),
        "nrc_V_mean": np.where(hits == 0, 0.5, rng.normal(0.56, 0.06, n)),
        "nrc_V_std": np.where(hits == 0, 0.0, 0.13),
        "nrc_A_mean": np.where(hits == 0, 0.5, rng.normal(0.46, 0.05, n)),
        "nrc_A_std": np.where(hits == 0, 0.0, 0.11),
    })


def test_baseline_returns_the_nrc_means(toy):
    """The baseline is exactly the provided NRC mean."""
    pred = NRCBaseline().predict(toy)
    assert list(pred.columns) == config.TARGETS
    np.testing.assert_allclose(pred[VALENCE], toy["nrc_V_mean"])


def test_shrinkage_behaviour(toy, tmp_path):
    """No hit -> parliament mean; many hits -> close to own mean; save/load round-trip."""
    model = NRCShrinkage().fit(toy)
    pred = model.predict(toy)
    hits = np.round(np.expm1(toy["nrc_hit_count_log"]))
    mu = {g: model.params[VALENCE][g]["mu"] for g in toy.source.unique()}
    no_hit = hits == 0
    np.testing.assert_allclose(pred.loc[no_hit, VALENCE], toy.loc[no_hit, "source"].map(mu))
    many = hits >= 50
    gap_raw = (toy.loc[many, "nrc_V_mean"] - toy.loc[many, "source"].map(mu)).abs()
    gap_pred = (pred.loc[many, VALENCE] - toy.loc[many, "source"].map(mu)).abs()
    assert (gap_pred <= gap_raw + 1e-12).all()  # shrinks, never pushes away
    path = tmp_path / "p.joblib"
    model.save(path)
    pd.testing.assert_frame_equal(NRCShrinkage.load(path).predict(toy), pred)


def test_shrinkage_falls_back_to_global_without_source(toy):
    """Datasets without `source` (Italy) use the global estimates."""
    model = NRCShrinkage().fit(toy)
    pred = model.predict(toy.drop(columns="source"))
    assert pred.notna().all().all()
