# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for CPAR V2 (soft preferences, loss, split, inputs, submissions)."""
import importlib.util

import numpy as np
import pandas as pd
from scipy.special import expit

from hparis import config
from hparis.cpar import (
    VIEWS,
    family_scores,
    grouped_split,
    input_columns,
    reliability,
    soft_preferences,
)
from hparis.rankmodel import RankMLP, _group_anchor_grad, knn_pairs
from hparis.validity import RESERVED, stratified_auc

spec = importlib.util.spec_from_file_location("combine_axes", config.ROOT / "scripts" /
                                              "combine_axes.py")
combine_axes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine_axes)


def toy_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cols = {c for a in VIEWS for v in VIEWS[a].values() for c in v[0] + [m for m, _ in v[1]]}
    df = pd.DataFrame({c: rng.random(n) for c in sorted(cols)})
    df["nrc_n_hits"] = rng.integers(1, 40, n)
    df["nrc_no_hit"] = 0
    df["log_n_words"] = np.log(rng.integers(10, 500, n))
    df["n_copies_norm"] = 1
    return df


def test_soft_preferences_sign_and_symmetry():
    df = toy_frame()
    df.loc[0, [m for m, s in VIEWS["arousal"]["L"][1] if s > 0]] = 5.0   # speech 0: high L
    df.loc[0, [m for m, s in VIEWS["arousal"]["L"][1] if s < 0]] = -5.0
    fam = family_scores(df, "arousal")
    w = {"L": 1.0}
    rel, dup = reliability(df), np.ones(len(df))
    i, j = np.zeros(10, int), np.arange(1, 11)
    _, q, c = soft_preferences(fam, rel, dup, i, j, w)
    assert (q > 0.5).all()                       # more lexical arousal -> preferred
    _, q2, c2 = soft_preferences(fam, rel, dup, j, i, w)
    assert np.allclose(q + q2, 1, atol=1e-6) and np.allclose(c, c2)


def test_disagreeing_families_get_low_confidence():
    fam = pd.DataFrame({"L": [2.0, -2.0, 2.0, -2.0], "C": [-2.0, 2.0, 2.0, -2.0]})
    rel = {"L": np.ones(4), "C": np.ones(4)}
    _, q, c = soft_preferences(fam, rel, np.ones(4), np.array([0, 2]), np.array([1, 3]),
                               {"L": 1.0, "C": 1.0}, min_conf=0)
    assert abs(q[0] - 0.5) < 1e-6 and c[0] < 0.01      # L says i, C says j
    assert q[1] > 0.9 and c[1] > 0.5                    # both agree


def test_soft_loss_is_stable_and_gradient_matches_finite_differences():
    d = np.array([-800.0, -1.0, 0.0, 1.0, 800.0])
    q = np.array([0.0, 0.3, 0.5, 0.7, 1.0])
    loss = np.logaddexp(0, d) - q * d
    assert np.isfinite(loss).all() and (loss >= 0).all()
    rng = np.random.default_rng(1)
    s, qq, c = rng.normal(size=20), rng.random(20), rng.random(20)
    f = lambda x: (c * (np.logaddexp(0, x) - qq * x)).sum() / c.sum()
    g = c * (expit(s) - qq) / c.sum()
    fd = [(f(s + 1e-6 * e) - f(s - 1e-6 * e)) / 2e-6 for e in np.eye(20)]
    assert np.allclose(fd, g, atol=1e-7)


def test_group_anchor_gradient():
    rng = np.random.default_rng(2)
    s, g, t = rng.normal(size=(30, 1)), rng.integers(0, 3, 30), rng.normal(size=(3, 1))
    grad, _ = _group_anchor_grad(s, g, t, 0.5)
    sd = s[:, 0].std()

    def f(x):
        return 0.5 * sum(((x[g == p].mean() - x.mean()) / sd - t[p, 0]) ** 2 for p in range(3))
    fd = [(f(s[:, 0] + 1e-6 * e) - f(s[:, 0] - 1e-6 * e)) / 2e-6 for e in np.eye(30)]
    assert np.allclose(fd, grad[:, 0], atol=1e-4)


def test_fit_soft_learns_soft_order():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1500, 5)).astype(np.float32)
    i, j = rng.integers(0, 1500, 15000), rng.integers(0, 1500, 15000)
    q = expit(2 * (x[i, 0] - x[j, 0]))[:, None].astype(np.float32)
    m = RankMLP(5, n_out=1, seed=0)
    m.fit_soft(x, i, j, q, np.ones_like(q), epochs=3, batch=512, log=lambda s: None)
    assert np.corrcoef(m.predict(x)[:, 0], x[:, 0])[0, 1] > 0.95


def test_grouped_split_keeps_copies_together_and_pairs_do_not_cross():
    texts = pd.Series([f"t{k % 400}" for k in range(4000)])
    val = grouped_split(texts)
    assert pd.DataFrame({"t": texts, "v": val}).groupby("t")["v"].nunique().max() == 1
    rng = np.random.default_rng(4)
    glove, src = rng.normal(size=(4000, 5)), np.repeat(["a", "b"], 2000)
    tr_idx = np.flatnonzero(~val)
    i, j = knn_pairs(glove[tr_idx], 5, src[tr_idx])
    assert not val[tr_idx[i]].any() and not val[tr_idx[j]].any()


def test_reserved_columns_never_in_inputs():
    allowed = [*RESERVED, "glove_mean_00", "nrc_A_mean", "ctx_emotional_run_max",
               "en_intensifier_density", "native_negations_density", "nrc_D_mean"]
    for axis in VIEWS:
        for inputs in ("G", "CRG", "LRG", "LCG", "RG", "all", "v1xview"):
            assert not set(input_columns(allowed, axis, inputs)) & set(RESERVED)
    assert "nrc_A_mean" not in input_columns(allowed, "arousal", "CRG")
    assert "nrc_D_mean" in input_columns(allowed, "arousal", "CRG")


def test_stratified_auc_detects_shift():
    rng = np.random.default_rng(5)
    flag = rng.random(5000) < 0.05
    st = rng.integers(0, 4, 5000)
    assert abs(stratified_auc(rng.normal(size=5000), flag, st) - 0.5) < 0.06
    assert stratified_auc(rng.normal(size=5000) + 2 * flag, flag, st) > 0.85


def test_combine_axes_joins_on_id_not_position():
    v, a = config.TARGETS
    template = pd.DataFrame({"id": [3, 1, 2]})
    vs = pd.DataFrame({"id": [1, 2, 3], v: [0.1, 0.2, 0.3], a: 0.0})
    asub = pd.DataFrame({"id": [2, 3, 1], v: 0.0, a: [0.6, 0.7, 0.5]})
    out = combine_axes.combine(vs, asub, template)
    assert out["id"].tolist() == [3, 1, 2]
    assert out[v].tolist() == [0.3, 0.1, 0.2] and out[a].tolist() == [0.7, 0.5, 0.6]
    assert np.isfinite(out[[v, a]].to_numpy()).all()
