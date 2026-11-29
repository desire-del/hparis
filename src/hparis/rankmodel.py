# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Pairwise ranking model f(X) -> (valence, arousal): the final predictor, no student.

1. Pairs: each speech is compared with its k nearest neighbours in the provided GloVe space,
   within its parliament (same topic and institution as far as possible).
2. Preferences: a few internal lexicon / rhetoric columns each vote "i > j", "j > i" or
   "uncertain" (gap below `min_gap` std). A pair is kept for an axis when enough experts
   are decisive and agree; confidence = consensus share x decisive share.
3. Model: one MLP with two outputs, trained from scratch (numpy, no torch in the env) with
       L = sum_a c_a softplus(-r_a (f_a(x_i) - f_a(x_j)))  +  lambda * L_anchor
   L_anchor = squared distance between f_a(x) and the standardised NRC mean of the speech, a
   noisy numerical anchor (masked when NRC found no word), never treated as a label.
   Cross-view variant: the inputs exclude the columns that generate the preferences, so the
   model must recover the order from semantics, style and rhetoric.

Outputs are in NRC standard-deviation units: anchored variants are on the NRC scale
(mean 0 = NRC mean), ranking-only variants on an arbitrary scale. Calibration comes after.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors

AXES = ("valence", "arousal")
# Expert columns per axis: (column, sign); sign -1 means "higher value = lower score".
EXPERTS = {
    "valence": [("nrc_V_mean", 1), ("nrc_V_q10", 1), ("nrc_V_fraction_below_040", -1),
                ("ctx_extreme_negative_fraction", -1), ("ctx_extreme_positive_fraction", 1),
                ("en_positive_frame_density", 1), ("en_negative_frame_density", -1)],
    "arousal": [("nrc_A_mean", 1), ("nrc_A_q90", 1), ("nrc_A_fraction_above_060", 1),
                ("ctx_lexical_emotional_magnitude_mean", 1), ("en_intensifier_density", 1),
                ("en_confrontation_density", 1), ("exclamation_density", 1)],
}
ANCHORS = {"valence": "nrc_V_mean", "arousal": "nrc_A_mean"}
GENERATOR_PREFIXES = ("nrc_", "ctx_")
META_COLS = ("year", "date_valid", "n_copies", "n_copies_norm")


def input_columns(cols: list[str], cross_view: bool) -> list[str]:
    """Model inputs. Cross-view: no generator family and no expert column."""
    cols = [c for c in cols if c not in META_COLS]
    if not cross_view:
        return cols
    experts = {c for a in AXES for c, _ in EXPERTS[a]}
    return [c for c in cols if not c.startswith(GENERATOR_PREFIXES) and c not in experts]


def knn_pairs(glove: np.ndarray, k: int, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique (i, j) pairs, i < j, from the k cosine nearest neighbours within each group."""
    g = glove / np.maximum(np.linalg.norm(glove, axis=1, keepdims=True), 1e-9)
    keys = []
    for grp in np.unique(groups):
        idx = np.flatnonzero(groups == grp)
        nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(g[idx])
        nb = idx[nn.kneighbors(g[idx], return_distance=False)[:, 1:]].ravel()
        a, b = np.repeat(idx, k), nb
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keys.append(lo[lo != hi].astype(np.int64) * len(g) + hi[lo != hi])
    keys = np.unique(np.concatenate(keys))
    return keys // len(g), keys % len(g)


def vote(experts: np.ndarray, signs: np.ndarray, i: np.ndarray, j: np.ndarray,
         min_gap: float, min_decisive: int, min_consensus: float):
    """Expert votes on each pair -> kept mask, preference r (+1: i > j), confidence."""
    scale = np.nanstd(experts, axis=0)
    scale[~(scale > 0)] = 1.0
    d = np.nan_to_num((experts[i] - experts[j]) * signs / scale)
    pos, neg = (d > min_gap).sum(1), (d < -min_gap).sum(1)
    decisive = pos + neg
    cons = np.maximum(pos, neg) / np.maximum(decisive, 1)
    keep = (decisive >= min_decisive) & (cons >= min_consensus)
    return keep, np.where(pos >= neg, 1.0, -1.0), cons * decisive / experts.shape[1]


def preferences(experts_by_axis, i, j, min_gap=0.25, min_decisive=3, min_consensus=0.8):
    """(n_pairs, 2) preference and confidence matrices (confidence 0 = no preference)."""
    r = np.zeros((len(i), len(AXES)), np.float32)
    c = np.zeros_like(r)
    for a, (x, signs) in enumerate(experts_by_axis):
        keep, ra, ca = vote(x, signs, i, j, min_gap, min_decisive, min_consensus)
        r[:, a], c[:, a] = ra, np.where(keep, ca, 0.0)
    return r, c


class RankMLP:
    """x -> Linear(h1) -> ReLU -> Dropout -> Linear(h2) -> ReLU -> Linear(n_out), Adam."""

    def __init__(self, dim: int, n_out: int = 2, h1: int = 128, h2: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)

        def he(a, b):
            return rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32)

        self.p = {"W1": he(dim, h1), "b1": np.zeros(h1, np.float32),
                  "W2": he(h1, h2), "b2": np.zeros(h2, np.float32),
                  "W3": he(h2, n_out) * 0.1, "b3": np.zeros(n_out, np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t, self.rng = 0, rng

    def _forward(self, x, drop=0.0):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]
        a1, mask = np.maximum(z1, 0), None
        if drop:
            mask = (self.rng.random(a1.shape) > drop).astype(np.float32) / (1 - drop)
            a1 = a1 * mask
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0)
        return a2 @ p["W3"] + p["b3"], (x, z1, a1, mask, z2, a2)

    def predict(self, x: np.ndarray, batch: int = 65536) -> np.ndarray:
        return np.concatenate([self._forward(x[s:s + batch])[0]
                               for s in range(0, len(x), batch)])

    def _backward(self, g, cache):
        x, z1, a1, mask, z2, a2 = cache
        p = self.p
        grads = {"W3": a2.T @ g, "b3": g.sum(0)}
        g = (g @ p["W3"].T) * (z2 > 0)
        grads["W2"], grads["b2"] = a1.T @ g, g.sum(0)
        g = g @ p["W2"].T
        if mask is not None:
            g = g * mask
        g = g * (z1 > 0)
        grads["W1"], grads["b1"] = x.T @ g, g.sum(0)
        return grads

    def _adam(self, grads, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, gk in grads.items():
            if k.startswith("W"):
                gk = gk + wd * self.p[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            step = lr * (self.m[k] / (1 - b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - b2 ** self.t)) + eps)
            self.p[k] -= step.astype(np.float32)

    def fit(self, X, i, j, r, c, anchor=None, lam=0.0, epochs=3, batch=4096, lr=1e-3,
            wd=1e-4, drop=0.1, log=print):
        """r, c: (n_pairs, n_out). anchor: (n, n_out) standardised, NaN = no anchor."""
        use_anchor = lam > 0 and anchor is not None
        if use_anchor:
            amask = np.isfinite(anchor).astype(np.float32)
            anchor = np.nan_to_num(anchor).astype(np.float32)
        for ep in range(epochs):
            order = self.rng.permutation(len(i))
            l_rank = l_anc = 0.0
            for s in range(0, len(i), batch):
                b = order[s:s + batch]
                bi, bj, rb, cb, n = i[b], j[b], r[b], c[b], len(b)
                si, ci = self._forward(X[bi], drop)
                sj, cj = self._forward(X[bj], drop)
                m = rb * (si - sj)
                l_rank += float((cb * np.logaddexp(0, -m)).sum())
                gm = -cb * rb * expit(-m) / n   # d softplus(-m) / d s_i, per pair
                gi, gj = gm, -gm
                if use_anchor:
                    ei = amask[bi] * (si - anchor[bi])
                    ej = amask[bj] * (sj - anchor[bj])
                    l_anc += float((ei ** 2).sum() + (ej ** 2).sum()) / 2
                    gi, gj = gi + lam * ei / n, gj + lam * ej / n
                g1, g2 = self._backward(gi, ci), self._backward(gj, cj)
                self._adam({k: g1[k] + g2[k] for k in g1}, lr, wd)
            log(f"   epoch {ep + 1}/{epochs}: ranking {l_rank / len(i):.4f}"
                + (f", anchor {l_anc / len(i):.4f}" if use_anchor else ""))
        return self

    def fit_soft(self, X, i, j, q, c, groups=None, group_target=None, lam_group=0.0,
                 epochs=3, batch=4096, lr=1e-3, wd=1e-4, drop=0.1, pairs_per_epoch=None,
                 log=print):
        """Soft pairwise BCE (CPAR V2), normalised by the sum of confidences.

        q, c: (n_pairs, n_out) preference probability P(i > j) and confidence; hard labels
        are q in {0, 1}. Optional group anchor (M2): for each group p (parliament),
        lam_group * ((mean_p(s) - mean(s)) / std(s) - group_target[p])^2 on the batch,
        std treated as a constant; scale-free, so it survives the final affine calibration.
        Returns the list of per-epoch weighted losses."""
        hist = []
        for ep in range(epochs):
            order = self.rng.permutation(len(i))
            if pairs_per_epoch:
                order = order[:pairs_per_epoch]
            tot = wsum = anc = 0.0
            for s in range(0, len(order), batch):
                b = order[s:s + batch]
                bi, bj, qb, cb = i[b], j[b], q[b], c[b]
                si, ci = self._forward(X[bi], drop)
                sj, cj = self._forward(X[bj], drop)
                d = si - sj
                csum = max(float(cb.sum()), 1e-6)
                tot += float((cb * (np.logaddexp(0, d) - qb * d)).sum())
                wsum += csum
                g = cb * (expit(d) - qb) / csum
                gi, gj = g, -g
                if lam_group and groups is not None:
                    sc = np.concatenate([si, sj])
                    gr = np.concatenate([groups[bi], groups[bj]])
                    ga, l_a = _group_anchor_grad(sc, gr, group_target, lam_group)
                    anc += l_a
                    gi, gj = gi + ga[:len(b)], gj + ga[len(b):]
                g1, g2 = self._backward(gi, ci), self._backward(gj, cj)
                self._adam({k: g1[k] + g2[k] for k in g1}, lr, wd)
            hist.append(tot / max(wsum, 1e-6))
            log(f"   epoch {ep + 1}/{epochs}: soft ranking loss {hist[-1]:.4f}"
                + (f", group anchor {anc:.3f}" if lam_group else ""))
        return hist


def _group_anchor_grad(s: np.ndarray, g: np.ndarray, target: np.ndarray, lam: float):
    """Gradient of lam * sum_p ((mean_p - mean) / std - target_p)^2, std held constant."""
    n_groups = target.shape[0]
    grad = np.zeros_like(s)
    loss = 0.0
    cnt = np.bincount(g, minlength=n_groups).astype(np.float64)
    present = cnt > 0
    for a in range(s.shape[1]):
        x = s[:, a].astype(np.float64)
        sd = x.std() or 1.0
        mp = np.bincount(g, weights=x, minlength=n_groups) / np.maximum(cnt, 1)
        e = np.where(present, (mp - x.mean()) / sd - target[:, a], 0.0)
        loss += lam * float((e ** 2).sum())
        grad[:, a] = 2 * lam / sd * (e[g] / cnt[g] - e.sum() / len(x))
    return grad.astype(np.float32), loss
