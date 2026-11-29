# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Label-free validity checks based on chamber reactions (proxies, never labels).

Reactions (interruptions, applause, laughter) describe how the chamber reacted, so they are
excluded from model inputs (`hparis.columns`) and from the preference experts; they are kept
here as an outside criterion. `parenthesis_density` is reserved too: its rank correlation
with `native_bracketed_stage_density` is 0.99 on test (it is the stage-direction cue).

Metrics, all invariant to any increasing affine calibration:
- stratified AUC: P(score of a speech with the cue > score of one without), within the same
  parliament and length decile, averaged over the speeches with the cue;
- stratified SMD: standardised mean difference within the same strata;
- neighbour concordance: same AUC idea restricted to GloVe-neighbour pairs of the same
  parliament with similar length (topic control), one speech with the cue, one without.
Reactions are rare (0.1-1.3 % of speeches), so differences of a few AUC points are noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis.columns import REACTION_COLS

RESERVED = [*REACTION_COLS, "parenthesis_density"]
CUES = {
    "interruption": ["interruption_cue_present", "native_interruption_cue"],
    "applause": ["native_applause_cue"],
    "laughter": ["native_laughter_cue"],
}


def cue_flags(df: pd.DataFrame) -> dict[str, np.ndarray]:
    flags = {k: (df[cols].to_numpy() > 0).any(1) for k, cols in CUES.items()}
    flags["any"] = np.any(list(flags.values()), axis=0)
    return flags


def strata(df: pd.DataFrame, n_bins: int = 10) -> np.ndarray:
    """Parliament x length-decile (deciles computed within each parliament)."""
    dec = df.groupby("source")["log_n_words"].rank(pct=True).mul(n_bins).clip(0, n_bins - 1e-9)
    codes = pd.factorize(df["source"])[0]
    return codes * n_bins + dec.astype(int).to_numpy()


def stratified_auc(score: np.ndarray, flag: np.ndarray, st: np.ndarray) -> float:
    d = pd.DataFrame({"s": score, "f": flag, "g": st})
    d["r"] = d.groupby("g")["s"].rank()
    g = d.groupby("g").agg(n=("f", "size"), npos=("f", "sum"),
                           rsum=("r", lambda r: r[d.loc[r.index, "f"]].sum()))
    g = g[(g.npos > 0) & (g.npos < g.n)]
    auc = (g.rsum - g.npos * (g.npos + 1) / 2) / (g.npos * (g.n - g.npos))
    return float(np.average(auc, weights=g.npos)) if len(g) else float("nan")


def stratified_smd(score: np.ndarray, flag: np.ndarray, st: np.ndarray) -> float:
    d = pd.DataFrame({"s": score, "g": st})
    grp = d.groupby("g")["s"]
    z = ((d.s - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)).fillna(0)
    return float(z[flag].mean() - z[~flag].mean()) if flag.any() else float("nan")


def neighbour_concordance(score, flag, i, j, log_len, max_len_gap=0.5):
    """(concordance, n pairs) on neighbour pairs with exactly one speech carrying the cue."""
    m = (flag[i] != flag[j]) & (np.abs(log_len[i] - log_len[j]) < max_len_gap)
    pos = np.where(flag[i[m]], i[m], j[m])
    neg = np.where(flag[i[m]], j[m], i[m])
    diff = score[pos] - score[neg]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0))) if m.any() else float("nan"), int(m.sum())


def reaction_report(score: np.ndarray, df: pd.DataFrame, pairs=None) -> dict:
    """Flat dict of validity metrics for one score vector aligned with `df`."""
    st, flags, out = strata(df), cue_flags(df), {}
    src = df["source"].to_numpy()
    for k, f in flags.items():
        out[f"auc_{k}"] = stratified_auc(score, f, st)
        out[f"smd_{k}"] = stratified_smd(score, f, st)
    for s in np.unique(src):
        m = src == s
        out[f"auc_any_{s}"] = stratified_auc(score[m], flags["any"][m], st[m])
    # Equal weight per parliament (the pooled AUC is dominated by the Assemblee's cues).
    # On test it ranks the 4 scored arousal files like the leaderboard except the closest
    # pair (textlex 0.16 / NRC 0.11); it does NOT track valence.
    out["auc_any_bal"] = float(np.nanmean([out[f"auc_any_{s}"] for s in np.unique(src)]))
    if pairs is not None:
        out["nconc_any"], out["n_npairs_any"] = neighbour_concordance(
            score, flags["any"], pairs[0], pairs[1], df["log_n_words"].to_numpy())
    return out
