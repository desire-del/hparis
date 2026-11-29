# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Extra English-translation features (`en_*` cues, NRC/CTX interactions) and pseudo-speeches.

Reproduces 8 Family G (`en_*`) cues (`r >= 0.99` on EN) and 11 length-free interactions
(`docs/AXIS_FEATURES.md`, `docs/TRANSFER_EXPERIMENTS.md`). Strictly disjoint from
`validity.CONVERGENT` check columns so unsupervised validity remains independent.
Called by `transfer_fit.py`, `transfer.py`, and `meta_fit.py`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

WORD_RE = re.compile(r"[A-Za-z]+")

# 8 closed-class / structural Family G (`en_*`) features verified at Pearson r >= 0.99 on EN.
EN_CUE_LISTS: dict[str, frozenset[str]] = {
    "en_pronoun_i_density": frozenset({"i", "me", "my", "mine", "myself"}),
    "en_pronoun_we_density": frozenset({"we", "us", "our", "ours", "ourselves"}),
    "en_pronoun_you_density": frozenset({"you", "your", "yours", "yourself", "yourselves"}),
    "en_possessive_density": frozenset({
        "my", "your", "his", "her", "its", "our", "their",
        "mine", "yours", "hers", "ours", "theirs",
    }),
    "en_negation_density": frozenset({
        "no", "not", "never", "none", "nothing", "nobody", "nowhere",
        "neither", "nor", "cannot", "without", "hardly", "scarcely", "barely",
    }),
    "en_future_density": frozenset({
        "will", "shall", "tomorrow", "future", "upcoming", "soon", "next",
    }),
    "en_conditional_density": frozenset({
        "if", "unless", "whether", "provided", "suppose", "assuming",
    }),
}

EN_VAL_COLS: list[str] = [
    "en_negation_density", "en_question_last_quarter",
    "en_pronoun_you_density", "en_possessive_density",
    "en_future_density", "en_conditional_density", "en_pronoun_we_density",
]
EN_ARO_COLS: list[str] = [
    "en_pronoun_i_density", "en_pronoun_you_density",
    "en_possessive_density", "en_negation_density",
]
EN_TRANSFER_COLS: list[str] = list(dict.fromkeys(EN_VAL_COLS + EN_ARO_COLS))

IX_COLS: list[str] = [
    "ix_v_ext_sq", "ix_v_abs_dev", "ix_a_x_v_abs", "ix_a_x_d",
    "ix_v_x_d", "ix_a_x_v", "ix_a_skew", "ix_v_skew",
    "ix_neg_pos_a_gap", "ix_high_a_pol_sum", "ix_ext_pol_sum",
]


def _extract_en_one(text: str) -> dict[str, float]:
    """Compute the 8 faithful `en_*` Family G transfer cues for a single English text."""
    s = "" if pd.isna(text) else str(text)
    words = WORD_RE.findall(s.lower())
    n_w = max(len(words), 1)
    row = {col: sum(1 for w in words if w in vocab) / n_w for col, vocab in EN_CUE_LISTS.items()}
    n_ch = max(len(s), 1)
    q_pos = [i for i, ch in enumerate(s) if ch == "?"]
    row["en_question_last_quarter"] = sum(1 for i in q_pos if i / n_ch >= 0.75) / max(len(q_pos), 1)
    return row


def extract_en_cues(texts: pd.Series | list[str]) -> pd.DataFrame:
    """Compute the 8 `en_*` Family G columns for an iterable of English texts."""
    index = texts.index if isinstance(texts, pd.Series) else None
    return pd.DataFrame([_extract_en_one(t) for t in texts], index=index, columns=EN_TRANSFER_COLS)


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 11 length-free interaction and skewness features from provided NRC/CTX columns."""
    out = df.copy()
    v_mean = out["nrc_V_mean"].fillna(0.5)
    a_mean = out["nrc_A_mean"].fillna(0.5)
    d_mean = out["nrc_D_mean"].fillna(0.5)
    v_dev, a_dev, d_dev = v_mean - 0.5, a_mean - 0.5, d_mean - 0.5
    # U-shaped valence extremity captures the non-linear V-A relationship for linear models
    out["ix_v_ext_sq"] = v_dev ** 2
    out["ix_v_abs_dev"] = v_dev.abs()
    out["ix_a_x_v_abs"] = a_mean * v_dev.abs()
    out["ix_a_x_d"] = a_mean * d_mean
    out["ix_v_x_d"] = v_dev * d_dev
    out["ix_a_x_v"] = a_dev * v_dev
    # Mean minus median captures upper-tail arousal/valence peaks without order-stat length bias
    out["ix_a_skew"] = a_mean - out["nrc_A_median"].fillna(0.5)
    out["ix_v_skew"] = v_mean - out["nrc_V_median"].fillna(0.5)
    out["ix_neg_pos_a_gap"] = (
        out["ctx_arousal_mean_negative"].fillna(0.5) - out["ctx_arousal_mean_positive"].fillna(0.5)
    )
    out["ix_high_a_pol_sum"] = (
        out["ctx_negative_high_arousal_fraction"].fillna(0.0)
        + out["ctx_positive_high_arousal_fraction"].fillna(0.0)
    )
    out["ix_ext_pol_sum"] = (
        out["ctx_extreme_negative_fraction"].fillna(0.0)
        + out["ctx_extreme_positive_fraction"].fillna(0.0)
    )
    return out


def build_emobank_pseudo(eb_sub: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Concatenate contiguous same-document EmoBank sentences into word-weighted pseudo-speeches."""
    rng = np.random.default_rng(seed)
    tmp = eb_sub.copy()
    parts = tmp["id"].astype(str).str.rsplit("_", n=2, expand=True)
    tmp["doc"] = parts[0]
    tmp["pos"] = pd.to_numeric(parts[1], errors="coerce").fillna(0)
    tmp["nw"] = tmp["text"].fillna("").astype(str).str.split().str.len().clip(lower=1)
    rows = []
    for _, grp in tmp.sort_values(["doc", "pos"]).groupby("doc", sort=False):
        idxs = grp.index.to_list()
        i = 0
        while i < len(idxs):
            k = int(rng.integers(4, 11))
            chunk = grp.loc[idxs[i : i + k]]
            if len(chunk) >= 2:
                w = chunk["nw"].to_numpy(dtype=float)
                rows.append({
                    "text": " ".join(chunk["text"].astype(str)),
                    "V": float(np.average(chunk["V"].to_numpy(dtype=float), weights=w)),
                    "A": float(np.average(chunk["A"].to_numpy(dtype=float), weights=w)),
                })
            i += k
    return pd.DataFrame(rows, columns=["text", "V", "A"])


def build_parlasent_pseudo(
    ps_sub: pd.DataFrame, n_speeches: int = 1500, seed: int = 42,
) -> pd.DataFrame:
    """Build parliamentary pseudo-speeches (4-8 sents, 50% random + 50% polarity-coherent)."""
    if len(ps_sub) < 4 or n_speeches <= 0:
        return pd.DataFrame(columns=["sentence", "val_target"])
    rng = np.random.default_rng(seed)
    nw = ps_sub["sentence"].fillna("").astype(str).str.split().str.len().clip(lower=1).to_numpy(float)
    sents = ps_sub["sentence"].astype(str).to_numpy()
    ord3 = ps_sub["valence_ord"].to_numpy(dtype=float)
    v6 = (
        ps_sub["valence_6"].to_numpy(dtype=float)
        if "valence_6" in ps_sub.columns
        else np.full(len(ps_sub), np.nan)
    )
    # Use 6-level reconciliation where available, else map 3-level {0,1,2} -> {0.5,2.5,4.5}
    merged = np.where(np.isfinite(v6), v6, ord3 * 2.0 + 0.5)
    by_pol = {p: np.where(ord3 == p)[0] for p in (0, 1, 2) if (ord3 == p).any()}
    pols = list(by_pol)
    rows = []
    for j in range(n_speeches):
        k = int(rng.integers(4, min(9, len(sents) + 1)))
        if j % 2 == 0:
            idx = rng.choice(len(sents), size=k, replace=False)
        else:
            pool = by_pol[pols[int(rng.integers(len(pols)))]]
            idx = rng.choice(pool, size=min(k, len(pool)), replace=False)
        rows.append({
            "sentence": " ".join(sents[idx]),
            "val_target": float(np.average(merged[idx], weights=nw[idx])),
        })
    return pd.DataFrame(rows, columns=["sentence", "val_target"])
