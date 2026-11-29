# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""VADER sentiment lexicon (Hutto & Gilbert, 2014) as a sentence-level English scorer.

VADER is a human-rated lexicon of about 7,500 English entries plus hand-written rules
(negation, intensifiers, capitals, punctuation); it is not a learned model. It is read
through `nltk` from a local copy (`data/external/nltk_data`), so scoring runs offline.

Scored at sentence level (`chunk_words=1` in `ensemble_build.py`) and aggregated by word
count to match the target construction (`docs/V6_EXPERIMENTS.md`, `docs/METHOD_V6.md`). On
ParlaSent EN (human sentiment) VADER reaches Spearman 0.48 (3 levels) and 0.57 (6 levels),
the best single English valence scorer we tested. In `ensemble_build.py`, VADER is excluded
from the arousal axis because `1 - neu` tracks speech length (rho 0.38) and hurts reaction AUC.
Used by `ensemble_build.py`, `ensemble.py` / `ensemble_text.py`, `meta_fit.py`, `benchmarks.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hparis import config

NLTK_DIR = config.ROOT / "data" / "external" / "nltk_data"


def _analyzer():
    """VADER analyser read from the local nltk data folder (no network access)."""
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    return SentimentIntensityAnalyzer()


@dataclass
class VaderScorer:
    """Sentence-level VADER valence / arousal, length-weighted per speech."""

    analyzer: object = field(default_factory=_analyzer, repr=False)

    def score_sentences(self, sentences: pd.Series) -> pd.DataFrame:
        """Return `valence` (compound) and `arousal` (1 - neutral share) per sentence."""
        if len(sentences) == 0:
            return pd.DataFrame({"valence": np.empty(0), "arousal": np.empty(0)}, index=sentences.index)
        codes, uniques = pd.factorize(sentences.fillna("").astype(str), sort=False)
        n = len(uniques)
        val = np.empty(n, dtype=float)
        aro = np.empty(n, dtype=float)
        ps = self.analyzer.polarity_scores
        for i, s in enumerate(uniques):
            d = ps(s)
            val[i] = d["compound"]
            aro[i] = 1.0 - d["neu"]
        # Arousal is kept for standalone benchmarks; ensemble_build.py drops vader on arousal.
        return pd.DataFrame({"valence": val[codes], "arousal": aro[codes]}, index=sentences.index)
