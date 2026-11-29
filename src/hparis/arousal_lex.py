# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Sentence-level English arousal lexical scorer using Glasgow Norms and NRC-AIL.

Replaces surface-cue `intensity` (`docs/AROUSAL_RESOURCES.md` N8: lowers EN `A~length` from
0.425 to 0.172, restores reaction AUC > 0.5, improves EmoBank pseudo arousal). Combines
Glasgow Norms (1-9 -> 0-1) and NRC-AIL high-arousal max intensity (0-1) per sentence,
weighted by word count. Wired in `ensemble_build.py` and scored by `EnsembleScorer`.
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

GLASGOW_FILE = config.ROOT / "data" / "external" / "glasgow" / "GlasgowNorms.csv"
NRC_AIL_FILE = (
    config.ROOT
    / "data"
    / "external"
    / "nrc_ail"
    / "NRC-Emotion-Intensity-Lexicon"
    / "NRC-Emotion-Intensity-Lexicon-v1.txt"
)
HIGH_AROUSAL_EMOTIONS = frozenset({"anger", "fear", "joy", "surprise"})
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


def load_glasgow_arousal(path: Path = GLASGOW_FILE) -> dict[str, float]:
    """Load Glasgow Norms word arousal ratings rescaled from [1, 9] to [0, 1]."""
    norms: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # group header
        next(reader)  # M/SD/N subheader
        for row in reader:
            if row and row[2]:
                # Rescale Glasgow [1, 9] arousal mean (col 2) to [0, 1].
                norms[row[0].strip().lower()] = (float(row[2]) - 1.0) / 8.0
    return norms


def load_nrc_ail_arousal(
    path: Path = NRC_AIL_FILE,
    emotions: frozenset[str] = HIGH_AROUSAL_EMOTIONS,
) -> dict[str, float]:
    """Load NRC-AIL max intensity per word across high-arousal emotions in [0, 1]."""
    norms: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[1] in emotions:
                word, val = parts[0].strip().lower(), float(parts[2])
                if val > norms.get(word, -1.0):
                    norms[word] = val
    return norms


def score_lexicon_sentences(
    texts: pd.Series, lex: dict[str, float], default_val: float | None = None,
) -> pd.Series:
    """Score texts sentence-by-sentence, weighted by sentence word count."""
    prior = (
        float(np.mean(list(lex.values())))
        if default_val is None and lex
        else (0.5 if default_val is None else float(default_val))
    )
    out = np.empty(len(texts), dtype=float)
    for i, txt in enumerate(texts.fillna("").astype(str)):
        sents = [s for s in SENTENCE_END.split(txt) if s] or [txt]
        num, den = 0.0, 0.0
        for sent in sents:
            toks = [t.lower() for t in WORD_RE.findall(sent)]
            nw = max(len(toks), 1)
            vals = [lex[t] for t in toks if t in lex]
            if vals:
                num += nw * (sum(vals) / len(vals))
                den += nw
        out[i] = num / den if den > 0.0 else prior
    return pd.Series(out, index=texts.index, dtype=float)


@dataclass
class ArousalLexScorer:
    """Self-contained sentence-level Glasgow + NRC-AIL arousal scorer."""

    glasgow: dict[str, float] = field(default_factory=load_glasgow_arousal, repr=False)
    nrc_ail: dict[str, float] = field(default_factory=load_nrc_ail_arousal, repr=False)

    def score(self, texts: pd.Series) -> pd.DataFrame:
        """Return DataFrame with `glasgow` and `nrc_ail` arousal columns."""
        return pd.DataFrame(
            {
                "glasgow": score_lexicon_sentences(texts, self.glasgow),
                "nrc_ail": score_lexicon_sentences(texts, self.nrc_ail),
            },
            index=texts.index,
        )

    def save(self, path: Path) -> None:
        """Persist the self-contained scorer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> ArousalLexScorer:
        """Load a persisted scorer."""
        return joblib.load(path)
