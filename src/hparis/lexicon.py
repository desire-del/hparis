# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unsupervised valence / arousal scores built from the provided NRC VAD columns.

No label is used anywhere in this module.

- `NRCBaseline`: the mean NRC score of the words found in the speech (`nrc_V_mean`,
  `nrc_A_mean`). The data already sets it to 0.5 (neutral) when no word is found.
- `NRCShrinkage`: empirical-Bayes shrinkage of that mean towards the parliament average.
  A speech where NRC recognises 2 words gets a very noisy mean; it is pulled towards its
  parliament mean, with a strength that is estimated from the data itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from hparis import config

# Provided column for each target axis (see the features dictionary, family B).
AXES = {
    config.TARGETS[0]: ("nrc_V_mean", "nrc_V_std"),  # valence
    config.TARGETS[1]: ("nrc_A_mean", "nrc_A_std"),  # arousal
}
HIT_COUNT_COL = "nrc_hit_count_log"
NEEDED_COLS = ["source", HIT_COUNT_COL] + [c for pair in AXES.values() for c in pair]
GLOBAL = "__all__"  # fallback group for unknown parliaments (e.g. Italy has no `source`)


def nrc_hits(df: pd.DataFrame) -> np.ndarray:
    """Number of words found in the NRC lexicon (the column stores ln(1 + count))."""
    return np.round(np.expm1(df[HIT_COUNT_COL].to_numpy(dtype=float)))


def _groups(df: pd.DataFrame) -> pd.Series:
    """Parliament of each row, or GLOBAL when the column is missing."""
    if "source" in df.columns:
        return df["source"].astype(str)
    return pd.Series(GLOBAL, index=df.index)


class NRCBaseline:
    """Raw NRC mean of the recognised words. Nothing to fit."""

    name = "nrc"

    def fit(self, df: pd.DataFrame) -> NRCBaseline:
        """No-op, kept for a common interface with NRCShrinkage."""
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """One column per target, same order as config.TARGETS."""
        return pd.DataFrame(
            {target: df[mean_col].to_numpy(dtype=float) for target, (mean_col, _) in AXES.items()},
            index=df.index,
        )


@dataclass
class NRCShrinkage:
    """Empirical-Bayes shrinkage of the NRC mean towards the parliament mean.

    For a speech with n recognised words and word-level mean x:
        score = (n * x + k * mu) / (n + k),   with k = sigma2 / tau2
    - mu: mean of x in the parliament;
    - sigma2: pooled within-speech variance of word scores (from the `*_std` columns);
    - tau2: between-speech variance of the true speech score, estimated by the method of
      moments as var(x) - mean(sigma2 / n), floored to stay positive.
    k is the number of words at which the speech's own mean and the parliament mean
    weigh the same. All quantities are estimated without any label.
    """

    min_hits_for_variance: int = 2
    params: dict = field(default_factory=dict)
    name: str = "shrink"

    def fit(self, df: pd.DataFrame) -> NRCShrinkage:
        """Estimate mu, sigma2 and k per parliament (and globally) for each target."""
        n = nrc_hits(df)
        groups = _groups(df)
        self.params = {}
        for target, (mean_col, std_col) in AXES.items():
            x = df[mean_col].to_numpy(dtype=float)
            s2 = df[std_col].to_numpy(dtype=float) ** 2
            per_group = {}
            for g in [*groups.unique(), GLOBAL]:
                in_g = np.ones(len(df), bool) if g == GLOBAL else (groups == g).to_numpy()
                per_group[g] = self._estimate(x[in_g], s2[in_g], n[in_g])
            self.params[target] = per_group
        return self

    def _estimate(self, x: np.ndarray, s2: np.ndarray, n: np.ndarray) -> dict[str, float]:
        """Method-of-moments estimate of (mu, sigma2, tau2, k) for one group."""
        has_hits = n >= 1
        mu = float(np.mean(x[has_hits]))
        sigma2 = float(np.mean(s2[n >= self.min_hits_for_variance]))
        noise = float(np.mean(sigma2 / n[has_hits]))
        # Floor at 5 % of var(x) so that k stays finite even if the noise dominates.
        tau2 = max(float(np.var(x[has_hits])) - noise, 0.05 * float(np.var(x[has_hits])))
        return {"mu": mu, "sigma2": sigma2, "tau2": tau2, "k": sigma2 / tau2}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Shrunk score per target; unknown parliaments use the global estimates."""
        if not self.params:
            raise RuntimeError("NRCShrinkage must be fitted (or loaded) before predict")
        n = nrc_hits(df)
        groups = _groups(df)
        out = {}
        for target, (mean_col, _) in AXES.items():
            p = self.params[target]
            known = {g: p.get(g, p[GLOBAL]) for g in groups.unique()}
            mu = groups.map({g: v["mu"] for g, v in known.items()}).to_numpy(dtype=float)
            k = groups.map({g: v["k"] for g, v in known.items()}).to_numpy(dtype=float)
            x = df[mean_col].to_numpy(dtype=float)
            out[target] = (n * x + k * mu) / (n + k)
        return pd.DataFrame(out, index=df.index)

    def save(self, path) -> None:
        """Store the fitted parameters (a small dict) with joblib."""
        joblib.dump({"name": self.name, "params": self.params,
                     "min_hits_for_variance": self.min_hits_for_variance}, path)

    @classmethod
    def load(cls, path) -> NRCShrinkage:
        """Rebuild a fitted model from `save`."""
        state = joblib.load(path)
        return cls(min_hits_for_variance=state["min_hits_for_variance"], params=state["params"])


METHODS = {"nrc": NRCBaseline, "shrink": NRCShrinkage}
