# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for the unsupervised pipeline, on synthetic data (CI has no dataset)."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.annotation import assign, compare_to_humans, draw_items, icc1
from hparis.columns import allowed_numeric_columns, excluded_columns
from hparis.groups import group_folds, sitting_groups
from hparis.lexicon import NRCBaseline, NRCShrinkage
from hparis.validity import CHECK_COLUMNS, run_checks

VALENCE, AROUSAL = config.TARGETS


@pytest.fixture
def toy() -> pd.DataFrame:
    """400 fake speeches, 2 parliaments, NRC-like columns."""
    rng = np.random.default_rng(0)
    n = 400
    hits = rng.integers(0, 60, n)
    return pd.DataFrame({
        "id": np.arange(n),
        "clean_text": [f"speech {i}" for i in range(n)],
        "date": rng.choice(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], n),
        "source": rng.choice(["senat", "uk_commons"], n),
        "nrc_hit_count_log": np.log1p(hits),
        "nrc_V_mean": np.where(hits == 0, 0.5, rng.normal(0.56, 0.06, n)),
        "nrc_V_std": np.where(hits == 0, 0.0, 0.13),
        "nrc_A_mean": np.where(hits == 0, 0.5, rng.normal(0.46, 0.05, n)),
        "nrc_A_std": np.where(hits == 0, 0.0, 0.11),
        "log_n_words": rng.normal(4, 1, n),
        "exclamation_density": rng.random(n),
        "en_positive_frame_density": rng.random(n),
        "native_applause_cue": (rng.random(n) < 0.1).astype(int),
        "glove_mean_00": rng.random(n),
    })


def test_column_audit_excludes_glove_and_reactions(toy):
    """GloVe and audience reactions are never model inputs; NRC is."""
    assert {"glove_mean_00", "native_applause_cue"} <= set(excluded_columns(toy))
    allowed = allowed_numeric_columns(toy)
    assert "nrc_V_mean" in allowed and "glove_mean_00" not in allowed and "id" not in allowed


def test_folds_never_split_a_sitting(toy):
    """No (parliament, date) group is on both sides of a fold."""
    groups = sitting_groups(toy)
    for tr, va in group_folds(toy, n_splits=3):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])


def test_baseline_returns_the_nrc_means(toy):
    """The baseline is exactly the provided NRC mean."""
    pred = NRCBaseline().predict(toy)
    assert list(pred.columns) == config.TARGETS
    np.testing.assert_allclose(pred[VALENCE], toy["nrc_V_mean"])


def test_shrinkage_behaviour(toy, tmp_path):
    """No hit -> parliament mean; many hits -> close to own mean; save/load round-trip."""
    model = NRCShrinkage().fit(toy)
    pred = model.predict(toy)
    hits = np.round(np.expm1(toy["nrc_hit_count_log"]))
    mu = {g: model.params[VALENCE][g]["mu"] for g in toy.source.unique()}
    no_hit = hits == 0
    np.testing.assert_allclose(pred.loc[no_hit, VALENCE], toy.loc[no_hit, "source"].map(mu))
    many = hits >= 50
    gap_raw = (toy.loc[many, "nrc_V_mean"] - toy.loc[many, "source"].map(mu)).abs()
    gap_pred = (pred.loc[many, VALENCE] - toy.loc[many, "source"].map(mu)).abs()
    assert (gap_pred <= gap_raw + 1e-12).all()  # shrinks, never pushes away
    path = tmp_path / "p.joblib"
    model.save(path)
    pd.testing.assert_frame_equal(NRCShrinkage.load(path).predict(toy), pred)


def test_shrinkage_falls_back_to_global_without_source(toy):
    """Datasets without `source` (Italy) use the global estimates."""
    model = NRCShrinkage().fit(toy)
    pred = model.predict(toy.drop(columns="source"))
    assert pred.notna().all().all()


def test_validity_report_shape(toy):
    """The report has the expected columns and covers both axes."""
    report = run_checks(toy, NRCBaseline().predict(toy))
    assert list(report.columns) == CHECK_COLUMNS
    assert {"convergent", "external_reaction", "discriminant"} <= set(report.check)


def test_annotation_design(toy):
    """Each item gets 2 distinct annotators and the workload is balanced."""
    items = draw_items(toy, n=60)
    assigned = assign(items, n_annotators=6)
    per_item = assigned.groupby("item").annotator.nunique()
    assert (per_item == 2).all() and len(items) == 60
    load = assigned.annotator.value_counts()
    assert load.max() - load.min() <= 2


def test_icc_and_comparison():
    """Perfect agreement gives ICC = 1; a perfectly ranked method gives Spearman = 1."""
    items = [f"T{i}" for i in range(10)]
    ratings = pd.DataFrame({
        "annotator": ["A1"] * 10 + ["A2"] * 10,
        "item": items * 2,
        "valence": list(range(1, 11)) * 2,
        "arousal": list(range(1, 11)) * 2,
    })
    assert icc1(ratings, "valence") == pytest.approx(1.0)
    human = pd.DataFrame({"id": range(10), "valence": range(10), "arousal": range(10)})
    scores = pd.DataFrame({"id": range(10), f"m:{VALENCE}": np.arange(10) * 0.1,
                           f"m:{AROUSAL}": -np.arange(10)})
    result = compare_to_humans(human, scores).set_index("axis").spearman
    assert result["valence"] == pytest.approx(1.0) and result["arousal"] == pytest.approx(-1.0)
