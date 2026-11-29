# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Sentence-level English valence scorer built on the Hansard polarity lexicon.

Resource: `lexicon-polarity.csv` of Rheault, Beelen, Cochrane and Hirst (2016), "Measuring
Emotion in Parliamentary Debates with Automated Textual Analysis", PLoS ONE 11(12), published
by the authors at https://github.com/lrheault/emotion. It is a research lexicon (about 4,200
lemmas, polarity in [-1, 1]) induced from the British Hansard 1909-2013, so it knows the
parliamentary register that Warriner or NRC miss ("tribute", "commend", "disgraceful").
It is not a trained model. Files live in `data/external/hansard_lex/` (ignored by git).

The score follows `arousal_lex.score_lexicon_sentences`: lexicon hits are averaged inside each
sentence, then sentences are combined weighted by word count. Polarity is rescaled to [0, 1]
and a text without any hit gets the neutral 0.5. Wired in `ensemble_build.py` and scored by
`EnsembleScorer`, see `docs/HANSARD_LEX.md`.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import config

HANSARD_FILE = config.ROOT / "data" / "external" / "hansard_lex" / "lexicon-polarity.csv"
NEUTRAL = 0.5
WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")

# The lexicon stores lemmas, speeches contain inflected forms: try these cheap reductions.
_SUFFIX_RULES = (
    ("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""),
    ("s", ""), ("ly", ""), ("er", ""), ("est", ""),
)


def load_hansard_polarity(path: Path = HANSARD_FILE) -> dict[str, float]:
    """Load lemma polarity rescaled from [-1, 1] to [0, 1] (mean over parts of speech)."""
    sums: dict[str, list[float]] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            lemma = row["lemma"].strip().lower()
            sums.setdefault(lemma, []).append(float(row["polarity"]))
    return {lemma: (float(np.mean(vals)) + 1.0) / 2.0 for lemma, vals in sums.items()}


def lookup(token: str, lex: dict[str, float]) -> float | None:
    """Return the lexicon value of a token, trying its surface form and then simple lemmas."""
    if token in lex:
        return lex[token]
    for suffix, replacement in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: len(token) - len(suffix)] + replacement
            if base in lex:
                return lex[base]
    return None


def score_polarity_sentences(texts: pd.Series, lex: dict[str, float]) -> pd.Series:
    """Score texts sentence by sentence, weighted by sentence word count."""
    out = np.full(len(texts), NEUTRAL, dtype=float)
    for i, text in enumerate(texts.fillna("").astype(str)):
        sentences = [s for s in SENTENCE_END.split(text) if s] or [text]
        num, den = 0.0, 0.0
        for sentence in sentences:
            tokens = [t.lower() for t in WORD_RE.findall(sentence)]
            values = [v for v in (lookup(t, lex) for t in tokens) if v is not None]
            if values:
                weight = max(len(tokens), 1)
                num += weight * (sum(values) / len(values))
                den += weight
        if den > 0.0:
            out[i] = num / den
    return pd.Series(out, index=texts.index, dtype=float)


@dataclass
class HansardLexScorer:
    """Self-contained sentence-level Hansard polarity scorer (English valence)."""

    polarity: dict[str, float] = field(default_factory=load_hansard_polarity, repr=False)

    def score(self, texts: pd.Series) -> pd.Series:
        """Return the valence score in [0, 1] of each text."""
        return score_polarity_sentences(texts, self.polarity)

    def save(self, path: Path) -> None:
        """Persist the self-contained scorer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> HansardLexScorer:
        """Load a persisted scorer."""
        return joblib.load(path)
