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
               one word is matched (FAN covers few words).
Equal weights on purpose: there is no label to tune them on, and on ParlaSent the equal
average of `emobank` and `warriner` beats each of them (Spearman 0.55 vs 0.49 / 0.44).
Standardisation statistics come from unlabeled train speeches only.

The fitted object is self-contained (models, word tables, statistics): inference needs
neither data/external nor network access.

    python -m hparis.ensemble_fit                    # stratified sample of the train set
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.benchmarks import LexiconScorer, load_fan, load_warriner
from hparis.lexicon import AXES, NEEDED_COLS, NRCShrinkage

ENSEMBLE_FILE = config.MODELS_DIR / "ensemble.joblib"
ENGLISH = {"uk_commons", "us_congress"}
FRENCH = {"assemblee", "senat"}
AXIS_NAMES = {config.TARGETS[0]: "valence", config.TARGETS[1]: "arousal"}
COLUMNS = [config.ID_COL, config.TEXT_COL, *NEEDED_COLS]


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

    def components(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Raw component scores; NaN where a component does not apply to a speech."""
        lang = _language(df)
        text = df[config.TEXT_COL].fillna("").astype(str)
        out = {"nrc": self.nrc.predict(df)}
        en, fr = lang == "en", lang == "fr"
        emo = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
        war = emo.copy()
        fan = emo.copy()
        if en.any():
            pred = self.emobank_model.predict(text[en])
            emo.loc[en, :] = pred
            w = self.warriner.score(text[en])
            for target, axis in AXIS_NAMES.items():
                war.loc[en, target] = w[axis].where(w["coverage"] > 0)
        if fr.any():
            f = self.fan.score(text[fr])
            for target, axis in AXIS_NAMES.items():
                fan.loc[fr, target] = f[axis].where(f["coverage"] > 0)
        out.update({"emobank": emo, "warriner": war, "fan": fan})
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
                           for n, c in comps.items()], axis=1)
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


def build_default() -> EnsembleScorer:
    """Ensemble wired with the EmoBank model and the Warriner / FAN tables."""
    from hparis.emobank import MODEL_FILE

    return EnsembleScorer(emobank_model=joblib.load(MODEL_FILE)["model"],
                          warriner=load_warriner(), fan=load_fan())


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
