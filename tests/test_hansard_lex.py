# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.hansard_lex`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis.hansard_lex import (
    NEUTRAL,
    HansardLexScorer,
    load_hansard_polarity,
    lookup,
    score_polarity_sentences,
)


def _write_lexicon(path):
    path.write_text(
        "lemma,pos1,polarity,seed\n"
        "commend,v,1,0\n"
        "disgrace,n,-1,0\n"
        "high-quality,a,0.5,0\n"
        "mixed,a,0.2,0\n"
        "mixed,n,-0.2,0\n",
        encoding="utf-8",
    )


def test_load_rescales_polarity_and_averages_parts_of_speech(tmp_path):
    path = tmp_path / "lexicon-polarity.csv"
    _write_lexicon(path)
    lex = load_hansard_polarity(path)
    assert lex["commend"] == 1.0
    assert lex["disgrace"] == 0.0
    assert np.isclose(lex["mixed"], 0.5)
    assert np.isclose(lex["high-quality"], 0.75)


def test_lookup_reduces_inflected_forms():
    lex = {"commend": 1.0, "disgrace": 0.0}
    assert lookup("commended", lex) == 1.0
    assert lookup("commends", lex) == 1.0
    assert lookup("disgraced", lex) == 0.0
    assert lookup("table", lex) is None


def test_sentence_scores_follow_polarity_and_default_to_neutral():
    lex = {"commend": 1.0, "disgrace": 0.0}
    texts = pd.Series(["We commend this work.", "A total disgrace.", "Nothing to see here."])
    scores = score_polarity_sentences(texts, lex)
    assert scores.iloc[0] > NEUTRAL > scores.iloc[1]
    assert scores.iloc[2] == NEUTRAL


def test_sentences_are_weighted_by_word_count():
    lex = {"commend": 1.0, "disgrace": 0.0}
    short_pos = "Commend. This is a disgrace to all of the members of this House today."
    scores = score_polarity_sentences(pd.Series([short_pos]), lex)
    assert 0.0 < scores.iloc[0] < 0.5


def test_scorer_roundtrip(tmp_path):
    scorer = HansardLexScorer(polarity={"commend": 1.0, "disgrace": 0.0})
    texts = pd.Series(["We commend them.", "What a disgrace."])
    before = scorer.score(texts)
    path = tmp_path / "hansard_lex.joblib"
    scorer.save(path)
    after = HansardLexScorer.load(path).score(texts)
    assert before.tolist() == after.tolist()
    assert before.iloc[0] > before.iloc[1]
