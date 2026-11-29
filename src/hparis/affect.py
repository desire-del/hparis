# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Human-anchored affect transfer and calibration helpers (docs/AFFECT_TRANSFER.md).

- `chunk_scores`: score each sentence of a speech with the EmoBank teacher, then take the
  word-weighted mean (same idea as the target name `*_chunks_weighted_mean`).
- `bridge_columns`: provided families computed on the English translation of EVERY speech
  (B nrc_*, D glove_mean_*, G en_*, H ctx_*): a space shared by French and English.
- `shrink_spread`: give a bridged score the spread its reliability allows.
- `blend` / `to_scale`: best linear blend of candidates with known correlation to the
  target, then the target mean and standard deviation (the CCC is maximal there).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SENTENCE = re.compile(r"(?<=[.!?;])\s+")
BRIDGE_PREFIXES = ("nrc_", "glove_mean_", "en_", "ctx_")


def bridge_columns(columns: list[str]) -> list[str]:
    """Columns computed on the English translation of every speech (features dictionary)."""
    return [c for c in columns if c.startswith(BRIDGE_PREFIXES)]


def chunk_scores(model, texts: pd.Series) -> np.ndarray:
    """Word-weighted mean of the sentence scores of each speech (n_speeches x n_outputs)."""
    sents, owner, weight = [], [], []
    for i, text in enumerate(texts.fillna("").astype(str).to_numpy()):
        parts = [s for s in SENTENCE.split(text) if s.strip()] or [text]
        for s in parts:
            sents.append(s)
            owner.append(i)
            weight.append(max(len(s.split()), 1))
    pred = np.asarray(model.predict(pd.Series(sents)), dtype=float).reshape(len(sents), -1)
    w, owner = np.asarray(weight, dtype=float), np.asarray(owner)
    den = np.bincount(owner, weights=w, minlength=len(texts))
    num = np.column_stack([np.bincount(owner, weights=w * pred[:, j], minlength=len(texts))
                           for j in range(pred.shape[1])])
    return num / den[:, None]


def shrink_spread(pred: np.ndarray, reference_std: float, reliability: float) -> np.ndarray:
    """Same mean and ranking, standard deviation = reliability * reference_std.

    The best pooled prediction is mu + r * sigma * z: a score that reproduces the teacher
    with correlation r must not be more spread out than r times the teacher itself.
    """
    return pred.mean() + reliability * reference_std * (pred - pred.mean()) / pred.std()


def blend(preds: list[np.ndarray], rho: list[float] | None = None) -> tuple[np.ndarray, dict]:
    """Standardised blend with weights R^-1 rho; returns (score, info).

    For standardised candidates with correlations rho to the target and correlation matrix
    R between them, the best linear blend has weights R^-1 rho and correlation
    sqrt(rho' R^-1 rho) with the target. A single candidate is only standardised.
    """
    z = np.column_stack([(p - p.mean()) / p.std() for p in preds])
    if z.shape[1] == 1:
        return z[:, 0], {}
    if rho is None or len(rho) != z.shape[1]:
        raise ValueError("one rho per candidate is needed to blend")
    r = np.corrcoef(z, rowvar=False)
    rho_v = np.asarray(rho, dtype=float)
    w = np.linalg.solve(r, rho_v)
    expected = float(np.sqrt(rho_v @ w))
    w = w / np.abs(w).sum()
    info = {"corr": r[np.triu_indices_from(r, 1)].round(3).tolist(),
            "weights": w.round(3).tolist(), "expected_rho": round(expected, 3)}
    return z @ w, info


def to_scale(z: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Affine map to the target mean and standard deviation (keeps the ranking)."""
    return mean + std * (z - z.mean()) / z.std()
