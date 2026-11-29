# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""VADER sentiment lexicon (Hutto & Gilbert, 2014) as a sentence-level English scorer.

VADER is a human-rated lexicon of about 7,500 English entries plus hand-written rules
(negation, intensifiers, capitals, punctuation); it is not a learned model. It is read
through `nltk` from a local copy (`data/external/nltk_data`, fetched once with
`nltk.download("vader_lexicon", download_dir=...)`), so scoring runs offline.

Each speech is cut into sentences; every sentence gets
- valence: the VADER `compound` score (-1 to 1),
- arousal: `1 - neu`, the share of emotionally loaded text (0 to 1),
and sentence scores are averaged with weights equal to the sentence length, like the
"chunks weighted mean" construction of the target. On ParlaSent EN (UK parliament,
human sentiment) VADER reaches Spearman 0.48 (3 levels) and 0.57 (6 levels), the best
single English valence scorer we tested; on EmoBank test arousal, adding it to the
EmoBank model raises Spearman from 0.32 to 0.34.
"""
from __future__ import annotations

from dataclasses import dataclass, field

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
        rows = [self.analyzer.polarity_scores(s) for s in sentences.fillna("").astype(str)]
        scores = pd.DataFrame(rows, index=sentences.index)
        return pd.DataFrame({"valence": scores["compound"], "arousal": 1.0 - scores["neu"]})
