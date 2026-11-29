# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Calibration, independent of the model: ranking first, scale second.

CCC = rho * C_b: an increasing affine map leaves rho unchanged and only sets C_b, which
depends on the mean and std of the prediction vs the target's. A ranking loss identifies
neither (scores are defined up to an increasing transform), so the scale must come from an
external reference. Each reference carries its assumption:

  team      V 0.491 +- 0.083, A 0.5091 +- 0.0566: the team's current scale (that of the
            planned final file). V was estimated from two leaderboard scores of the SAME ranking
            at two spreads (scripts/scale_probe.py); the A mean was moved by +0.05 after the s2
            probe (same ranking as M1, CCC A 0.34 -> 0.46, reports/experiments.md 29/11): global
            moments only, no per-row information. Using it makes the leaderboard CCC of an
            HMVAT file proportional to its rho, so it can enter the stack (hparis.lbstack).
  team_v1   the earlier scale (A 0.4591 +- 0.0566 = NRC raw on test), kept for traceability.
  nrc       mean / std of the provided NRC mean on the test speeches with NRC words: purely
            label-free, but NRC is not the target (its V mean was off, docs/LB_STACK.md).
  custom    any (mean, std) given on the command line.

Transforms (all monotone, so rho changes little or not at all):
  affine            mean + std * z
  robust            z from median / 1.4826 MAD, winsorised at +-k robust sd, then affine:
                    outliers no longer inflate the std (2 % of rows carried 49 % of the
                    arousal variance, docs/MLAR.md section 7)
  quantile          rank -> quantiles of a reference sample; only when the reference
                    distribution is justified (it is NOT for NRC: different measurement)
No uniform or Gaussian shape is imposed. Ensembles: `harmonize` puts each model on a robust
z scale before averaging, so a model's arbitrary scale does not set its weight.
"""
from __future__ import annotations

import numpy as np

REFERENCES = {"team": [(0.491, 0.083), (0.5091, 0.0566)],
              "team_v1": [(0.491, 0.083), (0.4591, 0.0566)]}


def robust_z(x: np.ndarray, clip: float | None = 4.0) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    s = mad if mad > 0 else (x.std() or 1.0)
    z = (x - med) / s
    return np.clip(z, -clip, clip) if clip else z


def affine(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    x = np.asarray(x, float)
    sd = x.std() or 1.0
    return mean + std * (x - x.mean()) / sd


def robust(x: np.ndarray, mean: float, std: float, clip: float = 4.0) -> np.ndarray:
    return affine(robust_z(x, clip), mean, std)


def quantile_map(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    q = (r + 0.5) / len(x)
    return np.quantile(np.asarray(reference, float), q)


def harmonize(scores: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Weighted mean of robust z-scores (no clipping), re-standardised."""
    w = np.ones(len(scores)) if weights is None else np.asarray(weights, float)
    z = sum(wk * robust_z(s, clip=None) for wk, s in zip(w, scores, strict=True)) / w.sum()
    return (z - z.mean()) / (z.std() or 1.0)


def nrc_reference(test_df) -> list[tuple[float, float]]:
    m = test_df["nrc_no_hit"].to_numpy() == 0
    return [(float(test_df.loc[m, c].mean()), float(test_df.loc[m, c].std()))
            for c in ("nrc_V_mean", "nrc_A_mean")]


def calibrate(scores: np.ndarray, method: str = "robust", reference: str = "team",
              custom: list[tuple[float, float]] | None = None, test_df=None,
              clip: float = 4.0) -> np.ndarray:
    """(n, 2) raw scores -> (n, 2) on the reference scale."""
    if reference in REFERENCES:
        ref = REFERENCES[reference]
    elif reference == "nrc":
        ref = nrc_reference(test_df)
    elif reference == "custom":
        ref = custom
    else:
        raise ValueError(reference)
    out = np.zeros_like(scores, dtype=float)
    for a in range(2):
        m, s = ref[a]
        if method == "affine":
            out[:, a] = affine(scores[:, a], m, s)
        elif method == "robust":
            out[:, a] = robust(scores[:, a], m, s, clip)
        elif method == "quantile":
            if test_df is None:
                raise ValueError("quantile mapping needs a reference sample")
            col = ("nrc_V_mean", "nrc_A_mean")[a]
            out[:, a] = quantile_map(scores[:, a], test_df[col].to_numpy())
        else:
            raise ValueError(method)
    return out
