# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Feature groups, teacher families and the leakage-free ("blind") affect inputs.

Every provided numeric column becomes one token of the feature Transformer. Columns are
organised in groups read from the real column names (group embedding + group masking).

Teacher columns are the weak affect indicators (NRC V/A/D statistics, the `ctx_` columns that
are computed from the same NRC look-ups, and the rhetoric / exclamation experts of CPAR V2,
with their near-duplicates). They are reconstructed (masked feature modelling, cross-view
decoders) and they generate the pairwise preferences, but the affect path (the [VAL]/[ARO]
scores) never sees them: a student that sees its teacher copies its errors (rank vs xview,
docs/CPAR_V2.md). NRC dominance is excluded from the affect path too: same word look-ups as
NRC valence, so its errors are not independent of the valence teacher.
"""
from __future__ import annotations

import warnings

import numpy as np

from hparis.cpar import EXCLAM, NRC_FAMILIES, VIEWS
from hparis.validity import RESERVED

AXES = ("valence", "arousal")
META = ("year", "date_valid", "n_copies", "n_copies_norm", "is_formula", "nrc_n_hits")
FLAGS = ("nrc_no_hit", "ctx_no_negative_word", "ctx_no_positive_word", "ctx_no_negation_scope",
         "ctx_no_exclamation", "ctx_no_question")
GLOVE_PREFIX = "glove_mean_"
STAT_SUFFIXES = ("mean", "std", "min", "max", "median", "q10", "q90", "fraction_below_040",
                 "fraction_above_060", "mean_abs_neutral")

LENGTH = ["log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences",
          "mean_words_per_sentence", "std_words_per_sentence", "native_sentence_length_skew"]
LEXSTYLE = ["mean_word_length", "std_word_length", "median_word_length", "max_word_length",
            "type_token_ratio", "hapax_type_fraction", "uppercase_word_fraction",
            "numeric_token_fraction", "native_nonascii_character_fraction",
            "native_digit_character_fraction", "native_long_word_fraction",
            "native_titlecase_word_fraction", "native_word_bigram_repetition",
            "en_word_bigram_repetition"]
CTX_AROUSAL_WORDS = ("arousal", "magnitude", "emotional", "intensifier", "exclamation")


def nanmean(x: np.ndarray, axis: int) -> np.ndarray:
    """np.nanmean without the all-NaN warning (all-NaN rows give NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def group_of(col: str) -> str:
    """Feature group of a column (used for the group embedding and group masking)."""
    if col.startswith(GLOVE_PREFIX):
        return "glove"
    for ax in "VAD":
        if col.startswith(f"nrc_{ax}_"):
            return f"nrc_{ax}"
    if col.startswith("nrc_"):
        return "nrc_cov"
    if col.startswith("ctx_"):
        return "ctx_A" if any(w in col for w in CTX_AROUSAL_WORDS) else "ctx_V"
    if col in EXCLAM:
        return "exclam"
    if col in LENGTH:
        return "length"
    if col in LEXSTYLE:
        return "lexstyle"
    if col.startswith("native_") or col == "negation_word_fraction":
        return "punct" if ("question" in col or "punctuation" in col or "quote" in col) \
            else "rhet_native"
    if col.startswith("en_"):
        return "punct" if "question" in col else "rhet_en"
    return "punct"


def token_columns(allowed: list[str]) -> list[str]:
    """Columns that become feature tokens: allowed inputs minus meta, flags and reserved."""
    drop = set(META) | set(FLAGS) | set(RESERVED)
    return [c for c in allowed if c not in drop]


def teacher_columns(cols: list[str]) -> list[str]:
    """Weak affect indicators and their direct derivatives (never seen by the affect path)."""
    view_cols = {c for ax in AXES for cols_, _ in VIEWS[ax].values() for c in cols_}
    out = []
    for c in cols:
        if c.startswith(("nrc_V_", "nrc_A_", "nrc_D_", "ctx_")) or c in view_cols or c in EXCLAM:
            out.append(c)
    return out


def blind_columns(cols: list[str]) -> list[str]:
    """Inputs of the affect path: everything except the teacher columns."""
    t = set(teacher_columns(cols))
    return [c for c in cols if c not in t]


def decoder_targets(cols: list[str]) -> dict[str, list[str]]:
    """Cross-view reconstruction targets: per axis, every column of its CPAR views."""
    out = {}
    for ax in AXES:
        want = {c for cols_, _ in VIEWS[ax].values() for c in cols_}
        out[ax] = [c for c in cols if c in want]
    out["dominance"] = [c for c in cols if c.startswith("nrc_D_")]
    return out


def family_members(cols: list[str]) -> list[tuple[str, str, list[int], np.ndarray]]:
    """(axis, family, column indices, signs) for the 6 CPAR families L/C/R x V/A."""
    pos = {c: k for k, c in enumerate(cols)}
    out = []
    for ax in AXES:
        for fam, (_, members) in VIEWS[ax].items():
            m = [(pos[c], s) for c, s in members if c in pos]
            out.append((ax, fam, [k for k, _ in m], np.array([s for _, s in m], np.float32)))
    return out


def family_scores_z(z: np.ndarray, cols: list[str], nrc_no_hit: np.ndarray,
                    ref_stats: np.ndarray | None = None):
    """Family scores from robust-z features: mean of signed member z (NaN-aware).

    Returns (scores (n, 6) ordered [L_V, C_V, R_V, L_A, C_A, R_A], stats (6, 2) mean/std of
    the raw family means used to standardise; pass the train stats for val / test)."""
    fams = family_members(cols)
    raw = np.full((len(z), len(fams)), np.nan, np.float32)
    for k, (_, fam, idx, signs) in enumerate(fams):
        f = nanmean(z[:, idx] * signs, axis=1) if idx else np.full(len(z), np.nan)
        if fam in NRC_FAMILIES:
            f[nrc_no_hit == 1] = np.nan
        raw[:, k] = f
    if ref_stats is None:
        ref_stats = np.stack([nanmean(raw, 0), np.nanstd(raw, 0)], 1)
    sd = np.where(ref_stats[:, 1] > 0, ref_stats[:, 1], 1.0)
    return ((raw - ref_stats[:, 0]) / sd).astype(np.float32), ref_stats


FAMILY_NAMES = [f"{fam}_{ax[0].upper()}" for ax in AXES for fam in ("L", "C", "R")]
# Preference sources per axis: L and C share the NRC look-ups (partial rank corr 0.73 for
# valence; C rebuilds NRC arousal, docs/CPAR_V2.md), so they form ONE source "LC".
SOURCES = ("LC", "R")


def preference_sources(fam: np.ndarray) -> np.ndarray:
    """(n, 2 axes, 2 sources): LC = NaN-mean of L and C, R as is."""
    out = np.full((len(fam), 2, 2), np.nan, np.float32)
    for a in range(2):
        lc = fam[:, 3 * a: 3 * a + 2]
        out[:, a, 0] = nanmean(lc, axis=1)
        out[:, a, 1] = fam[:, 3 * a + 2]
    return out
