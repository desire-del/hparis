# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Language-aware blend of two independent valence predictors.

Two of our scorers reach valence along different routes:

* the lexicon/transfer ensemble (`hparis.ensemble.EnsembleScorer`), which combines
  standardised human-norm components and scores both languages directly;
* the EmoBank mimic (`hparis.v7_mimic.EmoBankMimic`), a sentence-level teacher trained on
  EmoBank ratings, applied directly to English text but only *through a bridge* (a
  regression from translation-derived columns) for French speeches.

Rule: within each language, z-score each predictor, take a weighted mean, z-score again
and map to one common output scale. The weights follow the reliability of each route:
in English both routes read the text itself (weights 1 : 1); in French the mimic is an
indirect, lower-fidelity bridge, so the direct ensemble counts twice (2 : 1). Language
levels are equalised (same mean and spread in each language), as in the ensemble.

    python -m hparis.blend_rule --ensemble ENS.csv --mimic MIMIC.csv \
        --arousal-from AROUSAL.csv --out submissions/s3_valence_candidate.csv

Each input CSV has the template layout (`id` + the two targets); the arousal column of
`--arousal-from` is copied unchanged. Speech parliaments are read from the test file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble_text import ENGLISH, FRENCH

V, A = config.TARGETS
# Reliability weights per language: direct text reading = 1, bridged reading = 1/2.
VALENCE_WEIGHTS = {"en": {"ensemble": 1.0, "mimic": 1.0},
                   "fr": {"ensemble": 2.0, "mimic": 1.0}}
# Common output scale of our valence predictions (EmoBank-rating spread mapped to [0, 1]).
VALENCE_SCALE = (0.50, 0.09)


def language_of(source: pd.Series) -> pd.Series:
    """'en' / 'fr' / 'other' from the parliament name."""
    src = source.astype(str)
    return pd.Series(np.select([src.isin(ENGLISH), src.isin(FRENCH)], ["en", "fr"], "other"),
                     index=source.index)


def _zscore(x: pd.Series) -> pd.Series:
    """Standardise a series (zero mean, unit sample std); constant input gives zeros."""
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def blend_by_language(scores: pd.DataFrame, language: pd.Series,
                      weights: dict[str, dict[str, float]] = VALENCE_WEIGHTS,
                      scale: tuple[float, float] = VALENCE_SCALE) -> pd.Series:
    """Weighted mean of within-language z-scores, mapped to `mean + std * z`, clipped to [0, 1].

    Args:
        scores: one column per predictor (names used as keys of `weights`), one row per speech.
        language: language label per row ('en', 'fr', ...), aligned with `scores`.
        weights: per-language predictor weights; languages absent from it use equal weights.
        scale: (mean, std) of the output, identical for every language.
    """
    z = pd.Series(np.nan, index=scores.index, dtype=float)
    for lang, idx in language.groupby(language).groups.items():
        w = weights.get(lang, {c: 1.0 for c in scores.columns})
        mixed = sum(wk * _zscore(scores.loc[idx, name]) for name, wk in w.items())
        z.loc[idx] = _zscore(mixed)
    mean, std = scale
    return (mean + std * z).clip(0.0, 1.0)


def build_submission(ensemble: pd.DataFrame, mimic: pd.DataFrame, arousal: pd.DataFrame,
                     source: pd.Series) -> pd.DataFrame:
    """Template-ordered submission: blended valence, arousal copied from `arousal`.

    All inputs are indexed by speech id; the output keeps the row order of `arousal`.
    """
    ids = arousal.index
    scores = pd.DataFrame({"ensemble": ensemble.loc[ids, V], "mimic": mimic.loc[ids, V]})
    valence = blend_by_language(scores, language_of(source.loc[ids]))
    return pd.DataFrame({config.ID_COL: ids, V: valence.to_numpy(),
                         A: arousal[A].to_numpy()})


def read_sources(path: Path = config.DATA_RAW / "x_test_final.csv") -> pd.Series:
    """Parliament of each test speech, indexed by id (read in chunks: the text is large)."""
    parts = pd.read_csv(path, usecols=[config.ID_COL, "source"], chunksize=50_000)
    return pd.concat(parts).set_index(config.ID_COL)["source"]


def main(argv: list[str] | None = None) -> None:
    """CLI: blend two prediction files into a submission (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--mimic", type=Path, required=True)
    parser.add_argument("--arousal-from", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    read = lambda p: pd.read_csv(p).set_index(config.ID_COL)
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[config.ID_COL])
    arousal = read(args.arousal_from).loc[template[config.ID_COL]]
    out = build_submission(read(args.ensemble), read(args.mimic), arousal, read_sources())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{args.out}: {len(out)} rows")


if __name__ == "__main__":
    main()
