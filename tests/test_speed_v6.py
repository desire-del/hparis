# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic non-regression tests for the v6 inference speed optimizations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.ensemble_text import chunked_model
from hparis.features_repro import _align_tokens
from hparis.fr_nrc import FrenchNRCScorer
from hparis.transfer_sent import extract_transfer_v2_fast
from hparis.vader import VaderScorer


def test_fr_nrc_cached_and_unpickled_equivalence() -> None:
    """Stem cache, MWE first-word filter, and unpickled fallback produce identical scores."""
    entries = pd.DataFrame({
        "french": ["joie", "bonheur", "mise en oeuvre", "colère", "peur"],
        "valence": [0.9, 0.95, 0.7, 0.1, 0.15],
        "arousal": [0.7, 0.6, 0.5, 0.85, 0.9],
    })
    scorer = FrenchNRCScorer(entries=entries, min_hits=2)
    texts = pd.Series([
        "La joie et le bonheur dans la mise en oeuvre!",
        "La joie et le bonheur dans la mise en oeuvre!",
        "Colère et peur.",
        "",
    ])
    first = scorer.score(texts)
    # Simulate an unpickled instance missing lazy caches
    for attr in ("_stem_cache", "_val_first", "_aro_first"):
        if hasattr(scorer, attr):
            delattr(scorer, attr)
    second = scorer.score(texts)
    pd.testing.assert_frame_equal(first, second)


def test_vader_dedup_and_empty() -> None:
    """VaderScorer deduplication preserves scores and handles empty inputs."""
    try:
        vader = VaderScorer()
    except LookupError:  # VADER lexicon lives in data/external, absent from a bare clone
        pytest.skip("VADER lexicon not installed")
    empty = vader.score_sentences(pd.Series([], dtype=str))
    assert len(empty) == 0
    sents = pd.Series(["Great news!", "Terrible outcome.", "Great news!", ""])
    res = vader.score_sentences(sents)
    assert list(res.columns) == ["valence", "arousal"]
    assert np.isclose(res.iloc[0]["valence"], res.iloc[2]["valence"])
    assert np.isclose(res.iloc[0]["arousal"], res.iloc[2]["arousal"])


def test_chunked_model_dedup() -> None:
    """chunked_model deduplicating repeated chunks matches direct prediction."""
    class _DummyModel:
        def predict(self, texts):
            return np.array([[len(str(t)) * 0.01, len(str(t)) * 0.02] for t in texts])

    texts = pd.Series(["Hello world. Hello world.", "Hello world."])
    out = chunked_model(_DummyModel(), texts, chunk_words=1)
    assert list(out.columns) == list(config.TARGETS)
    assert np.allclose(out.iloc[0], out.iloc[1])


def test_align_tokens_mwe_first_equivalence() -> None:
    """MWE first-word filter matches full alignment and extract_transfer_v2_fast."""
    uni = {"good": (0.8, 0.5, 0.6), "bad": (0.2, 0.7, 0.4)}
    mwe = {("not", "good"): (0.3, 0.5, 0.4)}
    toks = ["this", "is", "not", "good", "and", "bad"]
    assert _align_tokens(toks, uni, mwe, 2) == _align_tokens(toks, uni, mwe, 2, frozenset({"not"}))
    feats = extract_transfer_v2_fast(pd.Series(["This is not good and bad!"]), uni, mwe, 2)
    assert len(feats) == 1
    assert np.isfinite(feats.to_numpy()).all()
