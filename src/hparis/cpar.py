# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""CPAR V2: views, signal families, soft pairwise preferences, expert weights.

One model per axis. Each axis has 4 views of the allowed columns:
  L lexical (NRC of that axis), C contextual (ctx_ of that axis), R rhetorical, G general.
A family = the "member" columns of a view that are monotone experts of the axis (sign +1 /
-1). A variant picks the supervising families and the input views; a supervising view is
always removed from the inputs (cross-view), with its near-duplicates.

Soft preferences (per pair i, j):
  f_F(x)    family score = mean of robust z-scores of its members, re-standardised
  q_F       = sigmoid((f_F(x_i) - f_F(x_j)) / T)
  u_F       = w_F * reliability_F(i, j)       (NRC hits for L/C, word count for R; bounded)
  q         = sum u_F q_F / sum u_F            preference_probability
  c         = (1 - disagreement) * availability * (0.25 + 0.75 |2q - 1|) * duplicate weight
              preference_confidence, in [0, 1]; pairs with c < 0.02 are dropped
Hard preferences (the V1 vote) are kept as baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis.validity import RESERVED

META = ("year", "date_valid", "n_copies", "n_copies_norm")
EXCLAM = ["exclamation_density", "exclamation_present", "native_exclamation_sentence_fraction",
          "en_exclamation_sentence_fraction", "native_end_exclamation",
          "native_exclamation_first_quarter", "native_exclamation_last_quarter",
          "en_exclamation_last_quarter", "ctx_before_exclamation_arousal_mean",
          "ctx_no_exclamation"]


def _nrc(ax: str) -> list[str]:
    return [f"nrc_{ax}_{s}" for s in ("mean", "std", "min", "max", "median", "q10", "q90",
                                      "fraction_below_040", "fraction_above_060",
                                      "mean_abs_neutral")]


def _level(ax: str) -> list[tuple[str, int]]:
    return [(f"nrc_{ax}_{s}", 1) for s in ("mean", "median", "q10", "q90", "fraction_above_060")
            ] + [(f"nrc_{ax}_fraction_below_040", -1)]


# view -> (all columns of the view, monotone members used as experts)
VIEWS = {
    "arousal": {
        "L": (_nrc("A"), _level("A")),
        "C": (["ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
               "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
               "ctx_arousal_abs_adjacent_change", "ctx_arousal_abs_neutral_q90",
               "ctx_lexical_emotional_magnitude_mean", "ctx_emotional_run_mean",
               "ctx_emotional_run_max", "ctx_intensifier_scope_magnitude_mean",
               "ctx_intensifier_scope_hit_fraction", "ctx_before_exclamation_arousal_mean",
               "ctx_negation_scope_arousal_mean", "ctx_emotional_word_density_first_third",
               "ctx_emotional_word_density_last_third", "ctx_emotional_first_last_gap"],
              [("ctx_negative_high_arousal_fraction", 1), ("ctx_positive_high_arousal_fraction", 1),
               ("ctx_arousal_mean_negative", 1), ("ctx_arousal_mean_positive", 1),
               ("ctx_arousal_abs_neutral_q90", 1), ("ctx_lexical_emotional_magnitude_mean", 1),
               ("ctx_intensifier_scope_magnitude_mean", 1)]),
        "R": (["en_intensifier_density", "en_emphasis_density", "en_confrontation_density",
               "en_downtoner_density", "repeated_punctuation_density", "question_density",
               "uppercase_word_fraction", *EXCLAM],
              [("en_intensifier_density", 1), ("en_emphasis_density", 1),
               ("en_confrontation_density", 1), ("en_downtoner_density", -1),
               ("exclamation_density", 1), ("repeated_punctuation_density", 1)]),
    },
    "valence": {
        "L": (_nrc("V"), _level("V")),
        "C": (["ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction",
               "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
               "ctx_valence_std_high_arousal", "ctx_valence_abs_neutral_q90",
               "ctx_valence_abs_adjacent_change", "ctx_negation_scope_valence_mean",
               "ctx_negation_scope_positive_fraction", "ctx_negation_scope_negative_fraction",
               "ctx_after_question_valence_mean", "ctx_mixed_valence_local_fraction",
               "ctx_no_negative_word", "ctx_no_positive_word"],
              [("ctx_extreme_positive_fraction", 1), ("ctx_extreme_negative_fraction", -1),
               ("ctx_positive_high_arousal_fraction", 1),
               ("ctx_negative_high_arousal_fraction", -1)]),
        "R": (["en_positive_frame_density", "en_negative_frame_density",
               "native_positive_frame_density", "native_negative_frame_density",
               "en_negative_positive_frame_ratio", "en_thanks_density",
               "en_cooperation_density", "en_confrontation_density"],
              [("en_positive_frame_density", 1), ("en_negative_frame_density", -1),
               ("native_positive_frame_density", 1), ("native_negative_frame_density", -1),
               ("en_thanks_density", 1), ("en_cooperation_density", 1),
               ("en_confrontation_density", -1)]),
    },
}
# V1 experts (hard vote baseline, A0 / V10).
V1_EXPERTS = {
    "valence": [("nrc_V_mean", 1), ("nrc_V_q10", 1), ("nrc_V_fraction_below_040", -1),
                ("ctx_extreme_negative_fraction", -1), ("ctx_extreme_positive_fraction", 1),
                ("en_positive_frame_density", 1), ("en_negative_frame_density", -1)],
    "arousal": [("nrc_A_mean", 1), ("nrc_A_q90", 1), ("nrc_A_fraction_above_060", 1),
                ("ctx_lexical_emotional_magnitude_mean", 1), ("en_intensifier_density", 1),
                ("en_confrontation_density", 1), ("exclamation_density", 1)],
}
NRC_FAMILIES = ("L", "C")  # reliability from NRC hits; R from word count


def grouped_split(text_norm: pd.Series, n_parts: int = 20) -> np.ndarray:
    """Validation mask: 1/n_parts of the speeches by hash of the normalised text, so every
    copy of a text falls on the same side. Done before any pair is built."""
    h = pd.util.hash_pandas_object(text_norm, index=False).to_numpy()
    return (h % n_parts) == 0


def input_columns(allowed: list[str], axis: str, inputs: str) -> list[str]:
    """Columns of the requested views.

    inputs: letters among L, C, R, G; 'all' (every allowed column); 'v1xview' (V1 inputs).
    G = allowed columns outside this axis' views, without any nrc_V_/nrc_A_ statistic and
    without any ctx_ column (NRC dominance and NRC coverage stay in G), so a supervising
    lexical or contextual view never comes back through the other axis' columns."""
    base = [c for c in allowed if c not in RESERVED and c not in META]
    if inputs == "all":
        return base
    if inputs == "v1xview":
        experts = {c for a in V1_EXPERTS for c, _ in V1_EXPERTS[a]}
        return [c for c in base if not c.startswith(("nrc_", "ctx_")) and c not in experts]
    views = VIEWS[axis]
    in_view = {c for v in views.values() for c in v[0]}
    keep = {c for v in inputs if v != "G" for c in views[v][0]}
    if "G" in inputs:
        keep |= {c for c in base if c not in in_view
                 and not c.startswith(("nrc_V_", "nrc_A_", "ctx_"))}
    return [c for c in base if c in keep]


def robust_z(x: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = x if ref is None else ref
    med = np.nanmedian(ref, axis=0)
    q1, q3 = np.nanpercentile(ref, [25, 75], axis=0)
    sd = np.nanstd(ref, axis=0)
    s = np.where(q3 - q1 > 0, (q3 - q1) / 1.349, np.where(sd > 0, sd, 1.0))
    return np.clip((x - med) / s, -5, 5)


def family_scores(df: pd.DataFrame, axis: str, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Standardised family score per speech (NaN for L/C when NRC found no word).

    Robust statistics come from `ref` (the training speeches) when given."""
    ref = df if ref is None else ref
    out = {}
    for name, (_, members) in VIEWS[axis].items():
        cols = [c for c, _ in members]
        signs = np.array([s for _, s in members], dtype=float)
        z = robust_z(df[cols].to_numpy(float), ref[cols].to_numpy(float)) * signs
        zr = robust_z(ref[cols].to_numpy(float)) * signs
        f, fr = z.mean(1), zr.mean(1)
        f = (f - np.nanmean(fr)) / (np.nanstd(fr) or 1.0)
        if name in NRC_FAMILIES:
            f[df["nrc_no_hit"].to_numpy() == 1] = np.nan
        out[name] = f.astype(np.float32)
    return pd.DataFrame(out, index=df.index)


def reliability(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Bounded measurement reliability per speech: saturates, so long texts are not favoured."""
    hits = df["nrc_n_hits"].to_numpy(float)
    words = np.exp(df["log_n_words"].to_numpy(float))
    r_nrc, r_txt = hits / (hits + 5.0), words / (words + 100.0)
    return {"L": r_nrc, "C": r_nrc, "R": r_txt}


def duplicate_weight(df: pd.DataFrame) -> np.ndarray:
    """Attenuated inverse frequency of the normalised text (formulas stay, but do not dominate)."""
    return 1.0 / np.sqrt(df["n_copies_norm"].to_numpy(float))


def soft_preferences(fam: pd.DataFrame, rel: dict, dupw: np.ndarray, i, j, weights: dict,
                     temperature: float = 1.0, min_conf: float = 0.02):
    """-> kept mask, preference probability q (P(i > j)), confidence c."""
    num = np.zeros(len(i))
    den = np.zeros(len(i))
    sabs = np.zeros(len(i))
    s = np.zeros(len(i))
    wtot = sum(weights.values())
    for f, w in weights.items():
        d = fam[f].to_numpy()[i] - fam[f].to_numpy()[j]
        ok = np.isfinite(d)
        qf = 1.0 / (1.0 + np.exp(-np.where(ok, d, 0.0) / temperature))
        u = np.where(ok, w * np.minimum(rel[f][i], rel[f][j]), 0.0)
        num += u * qf
        den += u
        sabs += u * np.abs(2 * qf - 1)
        s += u * (2 * qf - 1)
    q = np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)
    disagree = np.where(den > 0, (sabs - np.abs(s)) / np.maximum(den, 1e-12), 1.0)
    c = (1 - disagree) * (den / wtot) * (0.25 + 0.75 * np.abs(2 * q - 1))
    c = np.clip(c * np.sqrt(dupw[i] * dupw[j]), 0, 1)
    keep = c >= min_conf
    return keep, q.astype(np.float32), c.astype(np.float32)


def partial_rank_corr(fam: pd.DataFrame, log_len: np.ndarray) -> pd.DataFrame:
    """Spearman correlations between family scores with the length effect removed."""
    r = fam.rank(pct=True)
    lr = pd.Series(log_len, index=fam.index).rank(pct=True)
    res = {}
    for c in r:
        m = r[c].notna()
        beta = np.polyfit(lr[m], r[c][m], 1)
        res[c] = r[c] - np.polyval(beta, lr)
    return pd.DataFrame(res).corr()


def family_weights(fam: pd.DataFrame, log_len: np.ndarray, mode: str) -> dict[str, float]:
    """uniform | quality (share of informative speeches) | triad (cross-family agreement)."""
    names = list(fam.columns)
    if mode == "uniform":
        return dict.fromkeys(names, 1.0)
    if mode == "quality":
        # informative = defined and not at the family's modal value (sparse densities)
        q = {}
        for f in names:
            v = fam[f].dropna()
            q[f] = float(len(v) / len(fam) * (1 - (v == v.mode().iloc[0]).mean()))
        return {f: q[f] / max(q.values()) for f in names}
    if mode == "triad":
        r = partial_rank_corr(fam, log_len).to_numpy()
        b = {}
        for a, f in enumerate(names):
            o = [k for k in range(len(names)) if k != a]
            num, den = r[a, o[0]] * r[a, o[1]], r[o[0], o[1]]
            b[f] = float(np.clip(np.sqrt(num / den), 0.05, 0.95)) if num > 0 and den > 0 else 0.05
        w = {f: bb / (1 - bb ** 2) for f, bb in b.items()}
        return {f: w[f] / max(w.values()) for f in names}
    raise ValueError(mode)


def direct_score(fam: pd.DataFrame, weights: dict) -> np.ndarray:
    """Weighted mean of the available family scores: the no-network baseline."""
    num = sum(weights[f] * fam[f].fillna(0).to_numpy() for f in weights)
    den = sum(weights[f] * fam[f].notna().to_numpy() for f in weights)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
