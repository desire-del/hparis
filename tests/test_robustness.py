# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.robustness`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis import config
from hparis.meta import DEFAULT_COMPONENTS
from hparis.robustness import (
    add_analysis_groups,
    bootstrap_mean_ci,
    bridge_seed_stability,
    cross_parliament_transfer,
    evaluate_subgroups,
    meta_bootstrap_stability,
)

VAL, ARO = config.TARGETS


def _synthetic_speeches(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sources = np.where(np.arange(n) < n // 2, "uk_commons", "us_congress")
    dates = pd.date_range("1995-01-01", periods=n, freq="90D").strftime("%Y-%m-%d")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    log_len = rng.uniform(1.0, 5.0, size=n)
    df = pd.DataFrame({
        "source": sources,
        "date": dates,
        "log_n_words": log_len,
        "nrc_V_mean": x1,
        "nrc_A_mean": x2,
        "en_positive_frame_density": np.maximum(x1, 0),
        "en_negative_frame_density": np.maximum(-x1, 0),
        "en_emphasis_density": np.maximum(x2, 0),
        "applause": (x2 > 0.3).astype(int),
    })
    scores = pd.DataFrame({
        VAL: np.clip(0.5 + 0.1 * x1, 0.0, 1.0),
        ARO: np.clip(0.5 + 0.1 * x2, 0.0, 1.0),
    })
    return df, scores


def test_add_analysis_groups_and_bootstrap():
    df, _ = _synthetic_speeches(40)
    grouped = add_analysis_groups(df)
    assert "decade" in grouped.columns and "length_bin" in grouped.columns
    assert set(grouped["decade"]).issubset({"1990s", "2000s"})
    mean, std, lo, hi = bootstrap_mean_ci(np.arange(100, dtype=float), n_boot=100, seed=7)
    assert lo < mean < hi and std > 0.0


def test_evaluate_subgroups_flags_unreliable():
    df, scores = _synthetic_speeches(120)
    # Force strong length confounding on us_congress arousal
    mask_us = df["source"] == "us_congress"
    scores.loc[mask_us, ARO] = np.clip(0.2 + 0.1 * df.loc[mask_us, "log_n_words"], 0.0, 1.0)
    res = evaluate_subgroups(df, scores, "source", n_boot=50)
    assert set(res["group"]) == {"uk_commons", "us_congress"}
    us_row = res[res["group"] == "us_congress"].iloc[0]
    assert "|rho_A_len|>=0.3" in us_row["flags"]


def test_bridge_seed_stability_and_cross_parliament_transfer():
    rng = np.random.default_rng(11)
    n = 160
    df = pd.DataFrame({
        "source": np.where(np.arange(n) < n // 2, "uk_commons", "us_congress"),
        "date": pd.date_range("2000-01-01", periods=n, freq="7D").strftime("%Y-%m-%d"),
        "nrc_V_mean": rng.normal(size=n),
        "nrc_A_mean": rng.normal(size=n),
        "en_positive_frame_density": rng.normal(size=n),
        "en_intensifier_density": rng.normal(size=n),
    })
    teacher = {
        VAL: pd.Series(0.8 * df["nrc_V_mean"] + 0.4 * df["en_positive_frame_density"] + 0.1 * rng.normal(size=n)),
        ARO: pd.Series(0.8 * df["nrc_A_mean"] + 0.4 * df["en_intensifier_density"] + 0.1 * rng.normal(size=n)),
    }
    df_fr = df.iloc[:40].copy()
    df_fr["source"] = "assemblee"
    kw = {"axis_columns": False, "include_native": False, "ridge_blend_targets": (VAL, ARO)}

    fid, pairs = bridge_seed_stability(df, teacher, df_fr, seeds=(1, 2), bridge_kwargs=kw)
    assert len(fid) == 2 and len(pairs) == 2
    assert (pairs["pearson"] > 0.9).all()

    xfer, fr_ag = cross_parliament_transfer(df, teacher, df_fr, bridge_kwargs=kw)
    assert len(xfer) == 12
    assert set(xfer["train_regime"]) == {"uk_only", "us_only", "joint"}
    assert len(fr_ag) == 6


def test_meta_bootstrap_stability():
    rng = np.random.default_rng(5)
    n = 60
    all_comps = sorted({c for t in config.TARGETS for c in DEFAULT_COMPONENTS["en"][t]} | {"transfer_sent"})
    def _block(with_ps: bool = False):
        sig_v = rng.normal(size=n)
        sig_a = rng.normal(size=n)
        comps = {c: pd.DataFrame({VAL: sig_v + 0.2 * rng.normal(size=n), ARO: sig_a + 0.2 * rng.normal(size=n)})
                 for c in all_comps}
        meta = pd.DataFrame({"V": sig_v, "A": sig_a, "val_target": sig_v}) if with_ps else pd.DataFrame({"V": sig_v, "A": sig_a})
        return {"comps": comps, "meta": meta}
    bundle = {"eb_tr_s": _block(), "eb_tr_p": _block(), "ps_s": _block(True), "ps_p": _block(True)}
    out = meta_bootstrap_stability(bundle, seeds=(1, 2, 3))
    assert {"lang", "target", "component", "mean", "std"}.issubset(out.columns)
    assert (out["std"] >= 0.0).all()
