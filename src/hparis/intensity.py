# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Sentence-level English arousal intensity scorer (pure lexicon + surface cues).

Combines 7 per-sentence cues (intensifiers, negations, `!`, uppercase, repetitions,
Warriner valence extremity) via RidgeCV on EmoBank train+dev arousal, word-weighted per
speech. Kept for ablation/compatibility; replaced in v6 default by `arousal_lex`
(`docs/AROUSAL_RESOURCES.md` N8: surface cues gave `A~len` 0.425 and EN reaction AUC < 0.5).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis.benchmarks import load_warriner
from hparis.emobank import load_emobank
from hparis.features_cols import INTENSIFIERS, NEGATIONS

MODEL_FILE = config.MODELS_DIR / "intensity.joblib"
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
SENTENCE_END = r"(?<=[.!?;:])\s+"


def _warriner_valence_01() -> dict[str, float]:
    """Warriner word valence rescaled from [1, 9] to [0, 1]."""
    raw = load_warriner().norms["valence"]
    return {k: (v - 1.0) / 8.0 for k, v in raw.items()}


def sentence_intensity_matrix(
    sentences: pd.Series, val_norm: dict[str, float],
) -> np.ndarray:
    """Extract 7 intensity features per sentence."""
    rows = []
    for sent in sentences.fillna("").astype(str):
        toks = WORD_RE.findall(sent)
        n = max(len(toks), 1)
        low = [t.lower() for t in toks]
        n_int = sum(1 for t in low if t in INTENSIFIERS) / n
        n_neg = sum(1 for t in low if t in NEGATIONS or t.endswith("n't")) / n
        n_exc = sent.count("!") / n
        n_caps = sum(1 for t in toks if len(t) >= 2 and t.isupper()) / n
        adj_rep = sum(1 for a, b in itertools.pairwise(low) if a == b) / max(n - 1, 1)
        char_rep = 1.0 if REPEAT_CHAR_RE.search(sent) else 0.0
        v_dist = [abs(val_norm[t] - 0.5) for t in low if t in val_norm]
        v_mean = float(np.mean(v_dist)) if v_dist else 0.0
        v_max = float(np.max(v_dist)) if v_dist else 0.0
        rows.append([n_int, n_neg, n_exc, n_caps, adj_rep + 0.1 * char_rep, v_mean, v_max])
    return np.asarray(rows, dtype=float)


@dataclass
class IntensityScorer:
    """Sentence-level arousal intensity scorer, word-weighted per speech."""

    val_norm: dict[str, float] = field(default_factory=_warriner_valence_01, repr=False)
    scaler: StandardScaler = field(default_factory=StandardScaler)
    model: RidgeCV = field(default_factory=lambda: RidgeCV(alphas=np.logspace(0, 4, 15)))

    def fit(self, sentences: pd.Series, arousal: np.ndarray | pd.Series) -> IntensityScorer:
        """Fit scaler and RidgeCV on sentence-level human arousal ratings."""
        x = sentence_intensity_matrix(sentences, self.val_norm)
        x_sc = self.scaler.fit_transform(x)
        self.model.fit(x_sc, np.asarray(arousal, dtype=float))
        return self

    def score_sentences(self, sentences: pd.Series) -> pd.Series:
        """Predict arousal intensity for each sentence."""
        x = sentence_intensity_matrix(sentences, self.val_norm)
        return pd.Series(self.model.predict(self.scaler.transform(x)), index=sentences.index)

    def predict_texts(self, texts: pd.Series) -> pd.Series:
        """Split speeches into sentences, score, and aggregate by word-weighted mean."""
        rows = []
        for doc, text in texts.items():
            sents = [s for s in re.split(SENTENCE_END, str(text)) if s]
            if not sents:
                sents = [str(text)]
            for s in sents:
                rows.append((doc, s, max(len(s.split()), 1)))
        chunks = pd.DataFrame(rows, columns=["doc", "text", "n_words"])
        vals = self.score_sentences(chunks["text"]).to_numpy(dtype=float)
        w = chunks["n_words"].to_numpy(dtype=float)
        df_tmp = pd.DataFrame({"doc": chunks["doc"], "vw": vals * w, "w": w})
        grp = df_tmp.groupby("doc", sort=False).sum()
        return (grp["vw"] / grp["w"]).reindex(texts.index)

    def save(self, path: Path = MODEL_FILE) -> None:
        """Persist the fitted scorer (self-contained with word valence norms)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = MODEL_FILE) -> IntensityScorer:
        """Load a fitted intensity scorer."""
        return joblib.load(path)


def main() -> None:
    """Train IntensityScorer on EmoBank train+dev and save to models/intensity.joblib."""
    eb = load_emobank()
    tr = eb[eb["split"].isin(["train", "dev"])].reset_index(drop=True)
    # Import through the package so the pickle stores hparis.intensity.IntensityScorer, not
    # __main__.IntensityScorer (which cannot be loaded from other modules).
    from hparis.intensity import IntensityScorer as PackageScorer

    scorer = PackageScorer().fit(tr["text"], tr["A"])
    scorer.save(MODEL_FILE)
    print(f"IntensityScorer fitted on {len(tr)} EmoBank sentences -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
