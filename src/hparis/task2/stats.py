# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Light, interpretable statistics for Task 2 (no emotion model is trained here).

- `shift_share`: symmetric (Bennet) decomposition of a change in mean emotionality into an
  agenda-composition effect and a within-topic effect; exact, no reference period.
- `constant_composition`: emotionality with topic shares frozen at a reference mix.
- `AdditiveContext`: y = baseline + sum of group terms (global topic, local topic, source,
  time, format, interactions), ridge with one penalty per group, solved by normal equations
  on a sparse one-hot design. Each term is centred to mean 0 over the fitting data, so the
  terms plus the baseline rebuild the fitted value exactly (no double counting).
- `shapley_r2`: group Shapley attribution of out-of-sample R^2 (order-free).
- `cross_fit`: out-of-fold expected emotionality and its components -> CED.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import scipy.sparse as sp


# ------------------------------------------------------------------ shift-share
def shift_share(topic: np.ndarray, y: np.ndarray, period: np.ndarray, p0, p1,
                weights: np.ndarray | None = None) -> dict:
    """Symmetric decomposition of mean(y | p1) - mean(y | p0) over discrete topics."""
    w = np.ones(len(y)) if weights is None else weights
    d = pd.DataFrame({"k": topic, "y": y * w, "w": w, "p": period})
    d = d[d["p"].isin([p0, p1])]
    g = d.groupby(["p", "k"]).agg(sy=("y", "sum"), sw=("w", "sum")).reset_index()
    tab = g.pivot(index="k", columns="p", values="sw").fillna(0.0)
    sy = g.pivot(index="k", columns="p", values="sy").fillna(0.0)
    s0, s1 = tab[p0] / tab[p0].sum(), tab[p1] / tab[p1].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        m0, m1 = sy[p0] / tab[p0], sy[p1] / tab[p1]
    m0 = m0.fillna(m1)   # topic absent in one period: contributes through composition only
    m1 = m1.fillna(m0)
    comp = (s1 - s0) * (m0 + m1) / 2
    within = (m1 - m0) * (s0 + s1) / 2
    total = float((s1 * m1).sum() - (s0 * m0).sum())
    return {"total": total, "composition": float(comp.sum()), "within": float(within.sum()),
            "by_topic": pd.DataFrame({"share0": s0, "share1": s1, "mean0": m0, "mean1": m1,
                                      "composition": comp, "within": within})}


def bootstrap_shift_share(topic, y, period, p0, p1, n_boot: int = 200, seed: int = 0) -> dict:
    """Percentile CIs: speeches resampled with replacement within each period."""
    if n_boot <= 0:
        return {k: (float("nan"), float("nan")) for k in ("total", "composition", "within")}
    rng = np.random.default_rng(seed)
    m = np.isin(period, [p0, p1])
    topic, y, period = topic[m], y[m], period[m]
    idx0, idx1 = np.flatnonzero(period == p0), np.flatnonzero(period == p1)
    out = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))])
        r = shift_share(topic[b], y[b], period[b], p0, p1)
        out.append((r["total"], r["composition"], r["within"]))
    a = np.array(out)
    return {k: (float(np.percentile(a[:, j], 2.5)), float(np.percentile(a[:, j], 97.5)))
            for j, k in enumerate(("total", "composition", "within"))}


def constant_composition(topic: np.ndarray, y: np.ndarray, time: np.ndarray,
                         ref_share: pd.Series | None = None, kappa: float = 20.0) -> pd.DataFrame:
    """Per time unit: raw mean and mean at frozen topic shares.

    Topic means per time unit are shrunk toward the topic's overall mean with `kappa`
    pseudo-speeches, so that rare topic-years do not drive the index.
    """
    d = pd.DataFrame({"k": topic, "y": y, "t": time})
    overall = d.groupby("k")["y"].mean()
    ref = d["k"].value_counts(normalize=True) if ref_share is None else ref_share
    g = d.groupby(["t", "k"])["y"].agg(["sum", "count"]).reset_index()
    g["m"] = (g["sum"] + kappa * g["k"].map(overall)) / (g["count"] + kappa)
    rows = []
    for t, gt in d.groupby("t"):
        mt = g[g["t"] == t].set_index("k")["m"].reindex(ref.index).fillna(overall)
        rows.append({"t": t, "raw": gt["y"].mean(), "n": len(gt),
                     "constant_mix": float((ref * mt).sum() / ref.sum())})
    return pd.DataFrame(rows).set_index("t")


# ------------------------------------------------------------------ additive model
def one_hot(codes: np.ndarray, n_levels: int) -> sp.csr_matrix:
    n = len(codes)
    ok = codes >= 0
    return sp.csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), codes[ok])),
                         shape=(n, n_levels))


@dataclass
class AdditiveContext:
    """Ridge additive model over categorical groups; `groups` maps name -> (codes, n_levels)."""
    penalties: dict[str, float]
    coef_: dict[str, np.ndarray] = field(default_factory=dict)
    intercept_: float = 0.0
    centres_: dict[str, float] = field(default_factory=dict)

    def _design(self, groups: dict, names: list[str]):
        mats, slices, start = [], {}, 0
        for g in names:
            codes, n_lev = groups[g]
            mats.append(one_hot(codes, n_lev))
            slices[g] = slice(start, start + n_lev)
            start += n_lev
        return sp.hstack(mats, format="csr"), slices

    def fit(self, groups: dict, y: np.ndarray, names: list[str] | None = None):
        names = names or list(groups)
        self.names_ = names
        x, slices = self._design(groups, names)
        ym = y.mean()
        xtx = (x.T @ x).toarray().astype(np.float64)
        xty = np.asarray(x.T @ (y - ym)).ravel().astype(np.float64)
        colmean = np.asarray(x.sum(0), dtype=np.float64).ravel() / x.shape[0]
        # centre columns implicitly: (X - 1 mu')'(X - 1 mu') = X'X - n mu mu'
        n = x.shape[0]
        xtx -= n * np.outer(colmean, colmean)
        lam = np.concatenate([np.full(s.stop - s.start, self.penalties.get(g, 1.0))
                              for g, s in slices.items()])
        beta = np.linalg.solve(xtx + np.diag(lam), xty)
        self.coef_ = {g: beta[s] for g, s in slices.items()}
        self.centres_ = {g: float(colmean[s] @ beta[s]) for g, s in slices.items()}
        self.intercept_ = float(ym)
        return self

    def components(self, groups: dict) -> pd.DataFrame:
        """Centred group terms; baseline + sum(terms) = prediction."""
        out = {}
        for g in self.names_:
            codes, _ = groups[g]
            c = np.where(codes >= 0, self.coef_[g][np.clip(codes, 0, None)], 0.0)
            out[g] = c - self.centres_[g]
        return pd.DataFrame(out)

    def predict(self, groups: dict) -> np.ndarray:
        return self.intercept_ + self.components(groups).sum(1).to_numpy()


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def subset_groups(groups: dict, idx: np.ndarray) -> dict:
    return {g: (c[idx], n) for g, (c, n) in groups.items()}


def r2w(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    """(Weighted) R^2; w = 1 / copies gives one vote per distinct text."""
    if w is None:
        return r2(y, yhat)
    ym = np.average(y, weights=w)
    return float(1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ym) ** 2))


def oof_predict(groups: dict, y: np.ndarray, folds: np.ndarray, penalties: dict,
                names: list[str]) -> np.ndarray:
    """Out-of-fold predictions over all folds (text-grouped folds: no copy leaks)."""
    out = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        m = AdditiveContext(penalties).fit(subset_groups(groups, tr), y[tr], names)
        out[te] = m.predict(subset_groups(groups, te))
    return out


def shapley_r2(groups: dict, y: np.ndarray, blocks: dict[str, list[str]], penalties: dict,
               folds: np.ndarray, w: np.ndarray | None = None) -> tuple[dict, dict]:
    """Group Shapley values of the pooled out-of-fold R^2 (order-free attribution).

    A single hold-out fold is not used: one fold can hold thousands of copies of the same
    formula ("Très bien !"), which then dominates its R^2.
    """
    players = list(blocks)
    val = {(): 0.0}
    for r in range(1, len(players) + 1):
        for s in combinations(players, r):
            names = [g for p in s for g in blocks[p]]
            val[s] = r2w(y, oof_predict(groups, y, folds, penalties, names), w)
    n = len(players)
    phi = {}
    for p in players:
        tot = 0.0
        others = [q for q in players if q != p]
        for r in range(len(others) + 1):
            for s in combinations(others, r):
                wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
                with_p = tuple(q for q in players if q in s or q == p)
                tot += wgt * (val[with_p] - val[tuple(q for q in players if q in s)])
        phi[p] = tot
    return phi, {"+".join(k) if k else "none": v for k, v in val.items()}


def cross_fit(groups: dict, y: np.ndarray, folds: np.ndarray, penalties: dict,
              names: list[str]) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Out-of-fold expectation, its components and per-fold baselines (CED = y - expected)."""
    expected = np.zeros(len(y))
    comps = pd.DataFrame(0.0, index=np.arange(len(y)), columns=names)
    base = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = AdditiveContext(penalties).fit(subset_groups(groups, np.flatnonzero(tr)), y[tr], names)
        gte = subset_groups(groups, np.flatnonzero(te))
        c = m.components(gte)
        comps.loc[np.flatnonzero(te), names] = c.to_numpy()
        base[te] = m.intercept_
        expected[te] = m.intercept_ + c.sum(1).to_numpy()
    return expected, comps, base
