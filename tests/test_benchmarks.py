# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for the raw-text lexicon scorers and the ParlaSent loader (synthetic data)."""
import json

import pandas as pd
import pytest

from hparis.benchmarks import NEUTRAL_1_9, LexiconScorer, load_parlasent, tokenize


def test_tokenize_keeps_accents_and_apostrophes():
    """French accents and inner apostrophes survive tokenisation; digits are dropped."""
    assert tokenize("L'été 2024, c’est GÉNIAL !") == ["l'été", "c’est", "génial"]


def test_lexicon_scorer_mean_and_fallback():
    """Mean of matched words; neutral midpoint and zero coverage when nothing matches."""
    norms = pd.DataFrame({"valence": [8.0, 2.0], "arousal": [6.0, 4.0]}, index=["joy", "war"])
    scores = LexiconScorer(norms, "toy").score(pd.Series(["joy and war", "table"]))
    assert scores.loc[0, "valence"] == pytest.approx(5.0)
    assert scores.loc[0, "coverage"] == pytest.approx(2 / 3)
    assert scores.loc[1, "valence"] == NEUTRAL_1_9 and scores.loc[1, "coverage"] == 0


def test_parlasent_labels_are_ordered(tmp_path):
    """3-level labels map to 0..2 in both files; 6-level only where it exists."""
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text("\n".join(json.dumps(r) for r in [
        {"sentence": "a", "reconciliation": "Negative", "label": "Negative"},
        {"sentence": "b", "reconciliation": "M_Positive", "label": "Positive"}]))
    test.write_text(json.dumps({"sentence": "c", "label": "Neutral"}))
    df = load_parlasent([train, test]).set_index("sentence")
    assert df["valence_ord"].to_dict() == {"a": 0, "b": 2, "c": 1}
    assert df.loc["b", "valence_6"] == 4 and pd.isna(df.loc["c", "valence_6"])
