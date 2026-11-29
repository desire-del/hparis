# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.rankmodel (pairs, votes, two-output pairwise MLP)."""
import numpy as np

from hparis.rankmodel import RankMLP, input_columns, knn_pairs, vote


def test_cross_view_drops_generator_and_expert_columns():
    cols = ["nrc_V_mean", "ctx_emotional_run_max", "en_intensifier_density",
            "glove_mean_00", "native_negations_density", "year"]
    assert input_columns(cols, cross_view=False) == cols[:-1]
    assert input_columns(cols, cross_view=True) == ["glove_mean_00", "native_negations_density"]


def test_knn_pairs_stay_within_group_and_are_unique():
    rng = np.random.default_rng(0)
    groups = np.repeat(["a", "b"], 30)
    i, j = knn_pairs(rng.normal(size=(60, 5)), k=4, groups=groups)
    assert (i < j).all() and (groups[i] == groups[j]).all()
    assert len(set(zip(i, j, strict=True))) == len(i)


def test_vote_keeps_only_consensual_pairs():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
    keep, r, _ = vote(x, np.ones(3), np.array([0, 0]), np.array([1, 2]), 0.25, 2, 0.8)
    assert keep.tolist() == [True, False] and r[0] == -1.0


def test_two_output_mlp_learns_order_and_anchor_sets_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 6)).astype(np.float32)
    truth = np.column_stack([x[:, 0], x[:, 1] - x[:, 2]])
    i, j = rng.integers(0, 2000, 20000), rng.integers(0, 2000, 20000)
    r = np.sign(truth[i] - truth[j]).astype(np.float32)
    c = np.ones_like(r)
    rank = RankMLP(6, seed=0).fit(x, i, j, r, c, epochs=3, batch=512, log=lambda m: None)
    s = rank.predict(x)
    assert all(np.corrcoef(s[:, a], truth[:, a])[0, 1] > 0.9 for a in range(2))
    anchored = RankMLP(6, seed=0).fit(x, i, j, r, c, anchor=0.5 * truth, lam=5.0, epochs=3,
                                      batch=512, log=lambda m: None)
    assert abs(anchored.predict(x)[:, 0].std() - 0.5) < 0.2
