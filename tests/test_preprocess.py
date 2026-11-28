# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.preprocess, on small synthetic data (never the real files)."""
import numpy as np
import pandas as pd
import pytest

from hparis.preprocess import (
    DEFAULT_RULES,
    add_default_flags,
    add_meta,
    add_text_keys,
    check_default_rules,
    mask_defaults,
)

ALL_RULE_COLS = sorted({c for _, cols, _ in DEFAULT_RULES.values() for c in cols})


@pytest.fixture
def toy() -> pd.DataFrame:
    """3 fake speeches: row 0 has no NRC word, row 1 is a normal speech, row 2 has a bad date."""
    df = pd.DataFrame({
        "id": [0, 1, 2],
        "clean_text": ["Favorable.", "Nous refusons ce texte !", "favorable"],
        "date": ["2015-03-12", "2016-07-01", "2015-00-26"],
        "source": ["senat", "uk_commons", "assemblee"],
        "nrc_hit_count_log": np.log1p([0, 4, 1]),
        "nrc_V_fraction_below_040": [0.0, 0.25, 0.0],
        "nrc_V_fraction_above_060": [0.0, 0.5, 1.0],
        "ctx_negation_scope_hit_fraction": [0.0, 0.25, 0.0],
        "exclamation_present": [0, 1, 0],
        "question_present": [0, 0, 0],
    })
    for c in ALL_RULE_COLS:
        df[c] = 0.5
    df.loc[1, ALL_RULE_COLS] = 0.62  # real measurements
    df.loc[1, "ctx_after_question_valence_mean"] = 0.5  # fallback: no "?" in the text
    df.loc[2, ["nrc_V_mean", "ctx_arousal_mean_positive"]] = [0.81, 0.7]
    return df


def test_meta_keeps_year_of_invalid_dates(toy):
    out = add_meta(toy)
    assert out["year"].tolist() == [2015, 2016, 2015]
    assert out["date_valid"].tolist() == [True, True, False]
    assert out["lang"].tolist() == ["fr", "en", "fr"]


def test_meta_adds_missing_source():
    out = add_meta(pd.DataFrame({"date": ["2010-01-02", None]}), source="italia")
    assert out["source"].tolist() == ["italia"] * 2 and out["lang"].tolist() == ["it"] * 2
    assert out["year"].isna().tolist() == [False, True]
    with pytest.raises(ValueError):
        add_meta(pd.DataFrame({"date": ["2010-01-02"]}))


def test_flags_only_provable_fallbacks(toy):
    out = add_default_flags(toy)
    assert out["nrc_n_hits"].tolist() == [0, 4, 1]
    assert out["nrc_no_hit"].tolist() == [1, 0, 0]
    assert out["ctx_no_negation_scope"].tolist() == [1, 0, 1]
    assert out["ctx_no_question"].tolist() == [1, 1, 1]
    assert out["ctx_no_positive_word"].tolist() == [1, 0, 0]
    rates = check_default_rules(out)
    assert rates.loc["nrc_no_hit", "flagged"] == pytest.approx(1 / 3)
    assert rates["exceptions"].sum() == 0
    # provided values are never modified
    pd.testing.assert_frame_equal(out[toy.columns], toy)


def test_exact_rule_exception_raises(toy):
    toy.loc[0, "nrc_V_mean"] = 0.3  # "no NRC word" but not 0.5: the rule would be wrong
    with pytest.raises(AssertionError, match="nrc_no_hit"):
        check_default_rules(add_default_flags(toy))


def test_cross_text_rule_keeps_real_values(toy):
    # No "?" in the source text, but the translation has one: real value, not a fallback.
    toy.loc[2, "ctx_after_question_valence_mean"] = 0.71
    out = add_default_flags(toy)
    assert out["ctx_no_question"].tolist() == [1, 1, 0]
    assert check_default_rules(out).loc["ctx_no_question", "exceptions"] == 1
    assert mask_defaults(out).loc[2, "ctx_after_question_valence_mean"] == 0.71


def test_mask_defaults_sets_nan_only_on_flagged_cells(toy):
    masked = mask_defaults(add_default_flags(toy))
    assert masked.loc[0, ALL_RULE_COLS].isna().all()          # no NRC word at all
    assert masked.loc[1, "nrc_V_mean"] == 0.62                # real value kept
    assert np.isnan(masked.loc[1, "ctx_after_question_valence_mean"])
    assert masked.loc[2, "nrc_V_mean"] == 0.81                # has 1 NRC word
    assert np.isnan(masked.loc[2, "ctx_negation_scope_valence_mean"])


def test_text_keys_count_copies_across_files(toy):
    other = toy.iloc[[0]].assign(id=9)  # same text in another file
    a, b = add_text_keys([toy, other], min_copies=2)
    assert a["text_norm"].tolist() == ["favorable", "nous refusons ce texte", "favorable"]
    assert a["n_copies"].tolist() == [2, 1, 1]
    assert a["n_copies_norm"].tolist() == [3, 1, 3]
    assert a["is_formula"].tolist() == [1, 0, 0] and b["is_formula"].tolist() == [1]
