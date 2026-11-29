# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.italy` and `EnsembleScorer.bridge_other`."""
import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble import EnsembleScorer
from hparis.italy import agreement_summary, available_columns, length_adjusted_means, predict_italy


class _FakeBridge:
    def __init__(self, cols: list[str], value: float) -> None:
        self.feature_cols = cols
        self.value = value

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {t: np.full(len(df), self.value, dtype=float) for t in config.TARGETS},
            index=df.index,
        )


class _FakeMeta:
    def predict(self, z_by_target: dict, lang: pd.Series) -> dict[str, pd.Series]:
        return {t: z["nrc"].copy() for t, z in z_by_target.items()}


def _make_scorer(bridge_other: bool = False) -> EnsembleScorer:
    scorer = EnsembleScorer(
        arousal_peaks=False,
        debias_peaks=False,
        vader=None,
        restandardize=False,
        meta=_FakeMeta(),
        bridge=_FakeBridge(["nrc_V_mean", "nrc_A_mean"], value=2.0),
        bridge_other=bridge_other,
    )
    scorer.nrc.fit(_make_df())
    scorer.stats = {
        "nrc": {t: (0.5, 0.1) for t in config.TARGETS},
        "output": {t: (0.5, 0.1) for t in config.TARGETS},
    }
    return scorer


def _make_df(with_source: bool = False) -> pd.DataFrame:
    df = pd.DataFrame({
        "clean_text": ["buongiorno parlamento", "grazie presidente"],
        "nrc_hit_count_log": [2.0, 2.0],
        "nrc_V_mean": [0.4, 0.6],
        "nrc_V_std": [0.1, 0.1],
        "nrc_V_n_words_found": [5.0, 5.0],
        "nrc_A_mean": [0.4, 0.6],
        "nrc_A_std": [0.1, 0.1],
        "nrc_A_n_words_found": [5.0, 5.0],
        "nrc_V_min": [0.3, 0.3],
        "nrc_V_max": [0.7, 0.7],
        "nrc_A_min": [0.3, 0.3],
        "nrc_A_max": [0.7, 0.7],
    })
    if with_source:
        df["source"] = ["assemblee", "italia"]
    return df


def test_available_columns_handles_missing_id_and_source():
    """`available_columns` drops missing id/source from usecols and reports missing bridge cols."""
    scorer = _make_scorer()
    missing_none, usecols = available_columns(scorer, ["clean_text", "nrc_V_mean", "nrc_A_mean", "date"])
    assert missing_none == []
    assert "id" not in usecols and "source" not in usecols and "date" in usecols

    missing_one, _ = available_columns(scorer, ["clean_text", "nrc_V_mean"])
    assert missing_one == ["nrc_A_mean"]


def test_bridge_other_routes_no_source_rows_when_enabled():
    """`bridge_other=False` keeps NRC-only on rows without `source`; `True` applies the bridge."""
    df_it = _make_df(with_source=False)
    sc_off = predict_italy(_make_scorer(bridge_other=False), df_it, use_bridge=False)
    sc_on = predict_italy(_make_scorer(bridge_other=True), df_it, use_bridge=True)
    for t in config.TARGETS:
        assert not np.allclose(sc_off[t], 0.7)
        assert np.allclose(sc_on[t], 0.7)


def test_predict_italy_restores_bridge_other_flag():
    """`predict_italy` does not mutate `model.bridge_other` after returning."""
    scorer = _make_scorer(bridge_other=False)
    _ = predict_italy(scorer, _make_df(with_source=False), use_bridge=True)
    assert scorer.bridge_other is False


def test_agreement_and_length_adjusted_means():
    """`length_adjusted_means` removes a pure linear length bias between groups."""
    rng = np.random.default_rng(7)
    n = 200
    log_len = np.concatenate([rng.normal(3.0, 0.5, n // 2), rng.normal(5.0, 0.5, n // 2)])
    df = pd.DataFrame({
        "source": ["short_parl"] * (n // 2) + ["long_parl"] * (n // 2),
        "log_n_words": log_len,
    })
    base = 0.5 + 0.05 * log_len
    scores = pd.DataFrame({t: base for t in config.TARGETS})
    tables = length_adjusted_means(df, scores)
    for t in config.TARGETS:
        tbl = tables[t]
        assert abs(tbl.loc["long_parl", "raw"] - tbl.loc["short_parl", "raw"]) > 0.08
        assert abs(tbl.loc["long_parl", "adj"] - tbl.loc["short_parl", "adj"]) < 1e-10

    agg = agreement_summary(scores, scores + 0.02)
    assert np.allclose(agg["pearson"], 1.0)
    assert np.allclose(agg["mae"], 0.02)
