# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for v6 explainability helpers and plots."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from hparis import config
from hparis.explain_v6 import (
    compute_aggregates,
    compute_contributions,
    extract_bridge_importance,
    extract_meta_weights,
    feature_family,
    plot_aggregates,
    plot_bridge_importance,
    plot_contributions,
    plot_meta_weights,
)
from hparis.meta import MetaStack

VAL, ARO = config.TARGETS


def test_feature_family() -> None:
    assert feature_family("nrc_V_mean") == "nrc"
    assert feature_family("en_negation_density") == "en"
    assert feature_family("ctx_extreme_negative_fraction") == "ctx"
    assert feature_family("native_negations_density") == "native"
    assert feature_family("other_col") == "autre"


def test_extract_meta_weights_and_plot(tmp_path) -> None:
    meta = MetaStack(weights={
        "en": {VAL: {"nrc": 0.4, "emobank": 0.6}, ARO: {"nrc": 0.5, "emobank": 0.5}},
        "fr": {VAL: {"nrc": 0.3, "transfer": 0.7}, ARO: {"nrc": 0.2, "transfer": 0.8}},
    })
    df = extract_meta_weights(meta)
    assert set(df.columns) == {"lang", "target", "component", "weight"}
    assert len(df) == 8
    out = tmp_path / "weights.png"
    plot_meta_weights(df, out)
    assert out.exists() and out.stat().st_size > 0


def test_compute_contributions_and_plot(tmp_path) -> None:
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "source": ["uk_commons"] * 20 + ["assemblee"] * 20,
        config.TEXT_COL: ["speech text"] * n,
    })
    comps = {
        "nrc": pd.DataFrame({VAL: rng.normal(size=n), ARO: rng.normal(size=n)}),
        "emobank": pd.DataFrame({VAL: rng.normal(size=n), ARO: rng.normal(size=n)}),
        "bridge": pd.DataFrame({VAL: [np.nan] * 20 + list(rng.normal(size=20)),
                                ARO: [np.nan] * 20 + list(rng.normal(size=20))}),
        "fr_nrc": pd.DataFrame({VAL: [np.nan] * 20 + list(rng.normal(size=20)),
                                ARO: [np.nan] * 20 + list(rng.normal(size=20))}),
    }
    stats = {name: {t: (0.0, 1.0) for t in config.TARGETS} for name in comps}
    meta = MetaStack(
        components={"en": {VAL: ("nrc", "emobank"), ARO: ("nrc", "emobank")},
                    "fr": {VAL: ("nrc",), ARO: ("nrc",)}},
        models={"en": {VAL: np.array([0.4, 0.6]), ARO: np.array([0.3, 0.7])},
                "fr": {VAL: np.array([1.0]), ARO: np.array([1.0])}},
        weights={"en": {VAL: {"nrc": 0.4, "emobank": 0.6}, ARO: {"nrc": 0.3, "emobank": 0.7}},
                 "fr": {VAL: {"nrc": 1.0}, ARO: {"nrc": 1.0}}},
    )
    scorer = SimpleNamespace(stats=stats, drop={}, meta=meta, arousal_teacher_mix=0.0, fr_nrc_weight=0.25)
    contrib = compute_contributions(scorer, df, comps=comps)
    assert set(contrib["lang"]) == {"en", "fr"}
    assert (contrib["ablation_drop"] >= -1e-9).all()
    out = tmp_path / "contrib.png"
    plot_contributions(contrib, out)
    assert out.exists() and out.stat().st_size > 0


def test_extract_bridge_importance_and_plot(tmp_path) -> None:
    fake_booster = lambda g: SimpleNamespace(booster_=SimpleNamespace(feature_importance=lambda importance_type="gain": g))
    bridge = SimpleNamespace(
        _cols_for=lambda t: ["nrc_V_mean", "ctx_x", "en_y", "native_z"],
        models={VAL: fake_booster([10.0, 5.0, 3.0, 2.0]), ARO: fake_booster([2.0, 8.0, 6.0, 4.0])},
    )
    imp = extract_bridge_importance(bridge, top_k=3)
    assert len(imp) == 6
    assert imp[imp["target"] == VAL].iloc[0]["family"] == "nrc"
    out = tmp_path / "bridge.png"
    plot_bridge_importance(imp, out)
    assert out.exists() and out.stat().st_size > 0


def test_compute_aggregates_and_plot(tmp_path) -> None:
    df = pd.DataFrame({
        "source": ["uk_commons", "us_congress", "assemblee", "senat"] * 5,
        config.TEXT_COL: ["mot " * 5, "mot " * 25, "mot " * 80, "mot " * 200] * 5,
    })
    preds = pd.DataFrame({VAL: np.linspace(0.4, 0.6, 20), ARO: np.linspace(0.45, 0.55, 20)})
    src_df, len_df = compute_aggregates(df, preds)
    assert len(src_df) == 8
    assert len(len_df) == 8
    out = tmp_path / "agg.png"
    plot_aggregates(src_df, len_df, out)
    assert out.exists() and out.stat().st_size > 0
