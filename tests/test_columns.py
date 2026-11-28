# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.columns (adapted from Ayoub's tests on feat/columns-groups)."""
import numpy as np
import pandas as pd

from hparis.columns import allowed_numeric_columns, excluded_columns


def test_column_audit_excludes_glove_reactions_and_duplicates():
    """GloVe, audience reactions and exact duplicate columns are never model inputs."""
    rng = np.random.default_rng(0)
    n = 50
    toy = pd.DataFrame({
        "id": np.arange(n),
        "clean_text": [f"speech {i}" for i in range(n)],
        "date": "2020-01-01",
        "source": "senat",
        "nrc_V_mean": rng.normal(0.56, 0.06, n),
        "native_applause_cue": (rng.random(n) < 0.1).astype(int),
        "glove_mean_00": rng.random(n),
        "ctx_high_arousal_fraction": rng.random(n),
    })
    assert {"glove_mean_00", "native_applause_cue", "ctx_high_arousal_fraction"} <= set(
        excluded_columns(toy))
    allowed = allowed_numeric_columns(toy)
    assert allowed == ["nrc_V_mean"]
