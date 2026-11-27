# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Final unsupervised scorer: equal-weight ensemble of independent human-grounded signals.

Per speech and per axis (valence, arousal), the available components are standardised and
averaged, then mapped back to the NRC 0-1 scale:
- `nrc`      : NRC shrinkage (`lexicon.NRCShrinkage`), available for every speech;
- `emobank`  : TF-IDF + Ridge trained on EmoBank, English speeches only (UK, US);
- `warriner` : Warriner word norms on the raw English text (UK, US);
- `fan`      : FAN word norms on the raw French text (Assemblee, Senat), only when at least
               one word is matched (FAN covers few words);
- `nrc_peak` (arousal only): upper tail of the NRC arousal scores of the speech
  (mean + 1.28 sd, i.e. about the 90th percentile under normality);
- `lex_peak` (arousal only): mean of the 15 % most activating Warriner / FAN words.
Text components (`emobank`, `warriner`, `fan`) are scored on chunks of about `chunk_words`
words cut at sentence ends, then averaged with weights equal to the chunk length, which
mirrors the "chunks weighted mean" construction of the target and avoids diluting the
TF-IDF of long speeches. Peaks follow the literature on arousal: intense words are rare,
so a plain mean over all words flattens them.
Equal weights on purpose: there is no label to tune them on, and on ParlaSent the equal
average of `emobank` and `warriner` beats each of them (Spearman 0.55 vs 0.49 / 0.44).
Standardisation statistics come from unlabeled train speeches only.

The fitted object is self-contained (models, word tables, statistics): inference needs
neither data/external nor network access.

    python -m hparis.ensemble_fit                    # stratified sample of the train set
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.benchmarks import LexiconScorer, load_fan, load_warriner, tokenize
from hparis.lexicon import AXES, NEEDED_COLS, NRCShrinkage

ENSEMBLE_FILE = config.MODELS_DIR / "ensemble.joblib"
ENGLISH = {"uk_commons", "us_congress"}
FRENCH = {"assemblee", "senat"}
AXIS_NAMES = {config.TARGETS[0]: "valence", config.TARGETS[1]: "arousal"}
COLUMNS = [config.ID_COL, config.TEXT_COL, *NEEDED_COLS]
SENTENCE_END = r"(?<=[.!?;:])\s+"
PEAK_SHARE = 0.15   # share of the most activating words used for `lex_peak`
NRC_PEAK_Z = 1.28   # about the 90th percentile of a normal distribution


def chunk_texts(texts: pd.Series, chunk_words: int) -> pd.DataFrame:
    """Split each text into chunks of about `chunk_words` words at sentence ends.

    Returns one row per chunk: `doc` (index label of the text), `text`, `n_words`.
    `chunk_words <= 0` keeps one chunk per text.
    """
    rows = []
    for doc, text in texts.items():
        sentences = [s for s in re.split(SENTENCE_END, str(text)) if s]
        if chunk_words <= 0 or not sentences:
            rows.append((doc, str(text), max(len(str(text).split()), 1)))
            continue
        buffer, count = [], 0
        for sentence in sentences:
            buffer.append(sentence)
            count += len(sentence.split())
            if count >= chunk_words:
                rows.append((doc, " ".join(buffer), count))
                buffer, count = [], 0
        if buffer:
            rows.append((doc, " ".join(buffer), max(count, 1)))
    return pd.DataFrame(rows, columns=["doc", "text", "n_words"])


def weighted_by_doc(chunks: pd.DataFrame, values: pd.Series, weights: pd.Series) -> pd.Series:
    """Per-document mean of chunk values weighted by `weights` (NaN when total weight is 0)."""
    values = pd.Series(np.asarray(values, dtype=float), index=chunks.index)
    w = pd.Series(np.asarray(weights, dtype=float), index=chunks.index).where(values.notna(), 0.0)
    num = (values.fillna(0.0) * w).groupby(chunks["doc"]).sum()
    den = w.groupby(chunks["doc"]).sum()
    return (num / den).where(den > 0)


def lexicon_peak(scorer: LexiconScorer, texts: pd.Series, share: float = PEAK_SHARE) -> pd.Series:
    """Mean arousal of the `share` most activating matched words of each text (NaN if none)."""
    table = scorer.norms["arousal"]
    out = []
    for text in texts.fillna(""):
        values = np.sort([table[tok] for tok in tokenize(text) if tok in table])[::-1]
        top = max(1, int(np.ceil(share * len(values))))
        out.append(float(values[:top].mean()) if len(values) else np.nan)
    return pd.Series(out, index=texts.index)


def _language(df: pd.DataFrame) -> pd.Series:
    """'en', 'fr' or 'other' from the parliament (Italy has no `source` column)."""
    if "source" not in df.columns:
        return pd.Series("other", index=df.index)
    src = df["source"].astype(str)
    return pd.Series(np.select([src.isin(ENGLISH), src.isin(FRENCH)], ["en", "fr"], "other"),
                     index=df.index)


@dataclass
class EnsembleScorer:
    """Standardise-and-average ensemble; see module docstring."""

    nrc: NRCShrinkage = field(default_factory=NRCShrinkage)
    emobank_model: object = None
    warriner: LexiconScorer | None = None
    fan: LexiconScorer | None = None
    stats: dict = field(default_factory=dict)
    chunk_words: int = 50
    arousal_peaks: bool = True

    def _chunked_model(self, text: pd.Series) -> pd.DataFrame:
        """EmoBank model on chunks, length-weighted back to one score per speech."""
        chunks = chunk_texts(text, self.chunk_words)
        pred = np.asarray(self.emobank_model.predict(chunks["text"]))
        return pd.DataFrame({t: weighted_by_doc(chunks, pred[:, i], chunks["n_words"])
                             for i, t in enumerate(config.TARGETS)}).reindex(text.index)

    def _chunked_lexicon(self, scorer: LexiconScorer, text: pd.Series) -> pd.DataFrame:
        """Lexicon on chunks; chunks without any matched word get no weight."""
        chunks = chunk_texts(text, self.chunk_words)
        s = scorer.score(chunks["text"])
        weight = chunks["n_words"] * (s["coverage"] > 0)
        return pd.DataFrame({t: weighted_by_doc(chunks, s[axis], weight)
                             for t, axis in AXIS_NAMES.items()}).reindex(text.index)

    def components(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Raw component scores; NaN where a component does not apply to a speech."""
        lang = _language(df)
        text = df[config.TEXT_COL].fillna("").astype(str)
        empty = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
        out = {"nrc": self.nrc.predict(df), "emobank": empty.copy(), "warriner": empty.copy(),
               "fan": empty.copy()}
        en, fr = lang == "en", lang == "fr"
        if en.any():
            out["emobank"].loc[en, :] = self._chunked_model(text[en]).to_numpy()
            out["warriner"].loc[en, :] = self._chunked_lexicon(self.warriner, text[en]).to_numpy()
        if fr.any():
            out["fan"].loc[fr, :] = self._chunked_lexicon(self.fan, text[fr]).to_numpy()
        if self.arousal_peaks:
            arousal = config.TARGETS[1]
            mean_col, std_col = AXES[arousal]
            out["nrc_peak"] = empty.copy()
            out["nrc_peak"][arousal] = df[mean_col] + NRC_PEAK_Z * df[std_col]
            out["lex_peak"] = empty.copy()
            if en.any():
                out["lex_peak"].loc[en, arousal] = lexicon_peak(self.warriner, text[en])
            if fr.any():
                out["lex_peak"].loc[fr, arousal] = lexicon_peak(self.fan, text[fr])
        return out

    def fit(self, df: pd.DataFrame) -> EnsembleScorer:
        """Fit NRC shrinkage and the per-component mean/std on unlabeled speeches."""
        self.nrc.fit(df)
        comps = self.components(df)
        self.stats = {name: {t: (float(c[t].mean()), float(c[t].std())) for t in config.TARGETS}
                      for name, c in comps.items()}
        # Output scale: the NRC mean columns (0-1), a plausible scale for the hidden target.
        self.stats["output"] = {t: (float(df[col].mean()), float(df[col].std()))
                                for t, (col, _) in AXES.items()}
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Average of the standardised available components, on the NRC 0-1 scale."""
        comps = self.components(df)
        out = {}
        for t in config.TARGETS:
            z = pd.concat([(c[t] - self.stats[n][t][0]) / self.stats[n][t][1]
                           for n, c in comps.items()
                           if n in self.stats and np.isfinite(self.stats[n][t][1])], axis=1)
            mean_z = z.mean(axis=1, skipna=True)  # nrc is never missing
            mu, sd = self.stats["output"][t]
            out[t] = (mu + sd * mean_z).clip(0.0, 1.0)
        return pd.DataFrame(out, index=df.index)

    def save(self, path=ENSEMBLE_FILE) -> None:
        """Persist the whole fitted ensemble."""
        joblib.dump(self, path)

    @staticmethod
    def load(path=ENSEMBLE_FILE) -> EnsembleScorer:
        """Load a fitted ensemble."""
        return joblib.load(path)


def build_default(chunk_words: int = 50, arousal_peaks: bool = True) -> EnsembleScorer:
    """Ensemble wired with the EmoBank model and the Warriner / FAN tables."""
    from hparis.emobank import MODEL_FILE

    return EnsembleScorer(emobank_model=joblib.load(MODEL_FILE)["model"],
                          warriner=load_warriner(), fan=load_fan(),
                          chunk_words=chunk_words, arousal_peaks=arousal_peaks)


def sample_train(per_source: int, columns: list[str] | None = None,
                 chunksize: int = 100_000) -> pd.DataFrame:
    """Random sample of `per_source` speeches per parliament, read in chunks.

    The train file is sorted by parliament, so its first rows are not representative.
    """
    path = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    rng = np.random.default_rng(config.SEED)
    parts = [chunk.sample(frac=0.08, random_state=int(rng.integers(1 << 31)))
             for chunk in pd.read_csv(path, usecols=columns or COLUMNS, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=config.SEED)
    return df.groupby("source").head(per_source).reset_index(drop=True)
