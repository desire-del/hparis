# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.validity_checks, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.validity_checks import CHECK_COLUMNS, run_checks


@pytest.fixture
def toy() -> pd.DataFrame:
    """400 fake speeches with convergent, length and audience-reaction columns."""
    rng = np.random.default_rng(0)
    n = 400
    hits = rng.integers(0, 60, n)
    return pd.DataFrame({
        "nrc_V_mean": np.where(hits == 0, 0.5, rng.normal(0.56, 0.06, n)),
        "nrc_A_mean": np.where(hits == 0, 0.5, rng.normal(0.46, 0.05, n)),
        "log_n_words": rng.normal(4, 1, n),
        "exclamation_density": rng.random(n),
        "en_positive_frame_density": rng.random(n),
        "native_applause_cue": (rng.random(n) < 0.1).astype(int),
    })


def test_validity_report_shape(toy):
    """The report has the expected columns and covers both axes."""
    scores = pd.DataFrame(
        {config.TARGETS[0]: toy["nrc_V_mean"], config.TARGETS[1]: toy["nrc_A_mean"]},
        index=toy.index,
    )
    report = run_checks(toy, scores)
    assert list(report.columns) == CHECK_COLUMNS
    assert {"convergent", "external_reaction", "discriminant"} <= set(report.check)
