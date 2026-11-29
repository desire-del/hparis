# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Post-processing for short parliamentary interventions and repeated formulas.

Addresses two failure modes on short speeches (`docs/SHORT_SPEECHES.md` N9: 1-4 word
arousal CCC 0.641 -> 0.668 on EmoBank test, FR 12/12):
1. Exact duplicate procedural formulas are averaged (`dedup_predictions`).
2. Excess noise dispersion is shrunk toward the parliament mean via empirical-Bayes
   variance cap (`eb_cap`). Called at the end of `EnsembleScorer.predict` on [0, 1] scores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis import config

LENGTH_BINS = (-1, 4, 10, 25, 50, 10**9)
LENGTH_LABELS = ("1-4", "5-10", "11-25", "26-50", "51+")
MIN_BIN_ROWS = 5
SHORT_MODES = ("none", "eb_cap", "disp_cap")


def word_counts(texts: pd.Series) -> np.ndarray:
    """Whitespace-delimited word counts as a 1D integer array."""
    return texts.fillna("").astype(str).str.split().str.len().to_numpy(dtype=int)


def length_bins(n_words: np.ndarray) -> pd.Categorical:
    """Assign each speech to one of the 5 diagnostic length bins."""
    return pd.cut(n_words, bins=LENGTH_BINS, labels=LENGTH_LABELS)


def dedup_predictions(scores: pd.DataFrame, texts: pd.Series) -> pd.DataFrame:
    """Average predictions across exact duplicate texts so identical formulas match."""
    out = scores.copy()
    key = texts.fillna("").astype(str)
    for col in config.TARGETS:
        if col in out.columns:
            out[col] = out[col].groupby(key).transform("mean")
    return out


def _group_means(values: pd.Series, df: pd.DataFrame) -> np.ndarray:
    """Per-parliament mean when `source` is present, else global batch mean."""
    if "source" in df.columns:
        return values.groupby(df["source"].to_numpy()).transform("mean").to_numpy(dtype=float)
    return np.full(len(values), float(values.mean()), dtype=float)


def apply_short_speech_adjustment(
    scores: pd.DataFrame,
    df: pd.DataFrame,
    output_scale: dict[str, tuple[float, float]] | None = None,
    mode: str = "eb_cap",
    dedup: bool = True,
    cap_mult: float = 1.25,
    cap_power: float = 0.5,
    bin_reliability: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Apply duplicate averaging and length-aware variance-cap shrinkage to [0, 1] scores."""
    if mode not in SHORT_MODES:
        raise ValueError(f"Unknown short_speech_mode {mode!r}; expected one of {SHORT_MODES}")
    out = scores.copy()
    if dedup and config.TEXT_COL in df.columns:
        out = dedup_predictions(out, df[config.TEXT_COL])
    if mode == "none" or config.TEXT_COL not in df.columns or len(df) < MIN_BIN_ROWS:
        return out

    nw = word_counts(df[config.TEXT_COL])
    bins = length_bins(nw)
    scale = output_scale or {}

    for target in config.TARGETS:
        if target not in out.columns:
            continue
        vals = out[target].to_numpy(dtype=float).copy()
        mu_grp = _group_means(out[target], df)
        sd_ref = float(scale[target][1]) if target in scale else float(vals.std())
        if not np.isfinite(sd_ref) or sd_ref <= 1e-12:
            continue

        for label in LENGTH_LABELS:
            mask = np.asarray(bins == label)
            if int(mask.sum()) < MIN_BIN_ROWS:  # Sample std is unstable on tiny bins.
                continue
            sd_bin = float(vals[mask].std())
            if sd_bin <= 1e-12:
                continue
            if mode == "eb_cap":
                cap = cap_mult * sd_ref
                if sd_bin > cap:
                    w = (cap / sd_bin) ** cap_power
                    vals[mask] = mu_grp[mask] + w * (vals[mask] - mu_grp[mask])
            elif mode == "disp_cap":
                r = 1.0
                if bin_reliability and target in bin_reliability:
                    r = float(bin_reliability[target].get(label, 1.0))
                z_bin = (vals[mask] - float(vals[mask].mean())) / sd_bin
                vals[mask] = mu_grp[mask] + min(sd_bin, r * cap_mult * sd_ref) * z_bin
        out[target] = np.clip(vals, 0.0, 1.0)
    return out
