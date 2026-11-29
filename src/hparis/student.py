# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Denoising student: one LightGBM per axis distilled from an unsupervised teacher.

The teacher (see `hparis.student_fit`) averages standardised scores of several noisy
unsupervised predictors. The student learns it, from scratch, on provided numeric columns
only (no text, no pretrained model), so live inference reads a CSV and runs two boosters.

Inputs:
- families B `nrc_*`, D `glove_mean_*` (provided columns, allowed since 28/11), F `native_*`,
  G `en_*`, H `ctx_*`, taken as they are;
- family A surface columns (length, punctuation densities...), standardised *within* each
  language (French vs English), because a French and an English speech of the same content
  differ in word counts and punctuation habits;
- an English indicator.
Audience-reaction cues (applause, laughter, interruptions, stage directions) are never inputs.

Output: per axis, a z-score (`predict_z`) or the 0-1 scale of the submission (`predict`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hparis import config
from hparis.columns import DUPLICATE_COLS

STUDENT_FILE = config.MODELS_DIR / "student.joblib"
ENGLISH_SOURCES = frozenset({"uk_commons", "us_congress"})
PREFIXES = ("nrc_", "glove_mean_", "native_", "en_", "ctx_")
REACTION_PATTERN = re.compile(
    r"applause|laughter|interruption|bracketed_stage|square_bracket|reaction")
# Family A: language-dependent surface statistics, standardised within each language.
SURFACE_COLS = (
    "log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences", "mean_word_length",
    "std_word_length", "median_word_length", "max_word_length", "mean_words_per_sentence",
    "std_words_per_sentence", "type_token_ratio", "hapax_type_fraction",
    "uppercase_word_fraction", "numeric_token_fraction", "question_density",
    "exclamation_density", "ellipsis_density", "period_density", "comma_density",
    "semicolon_density", "colon_density", "dash_density", "quotation_density",
    "parenthesis_density", "repeated_punctuation_density", "question_present",
    "exclamation_present", "negation_word_fraction",
)
LANG_COL = "is_english"
# Picked for a 150k-row distillation set; strong L2 and subsampling keep the trees smooth.
LGB_PARAMS = {"n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 63,
              "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.6, "reg_lambda": 10.0, "verbose": -1, "n_jobs": 6,
              "random_state": config.SEED}
# Common output scale (mean, std) of the team's 0-1 prediction files.
OUTPUT_SCALE = {config.TARGETS[0]: (0.499, 0.091), config.TARGETS[1]: (0.513, 0.067)}


def is_reaction(column: str) -> bool:
    """True for audience-reaction cues, which describe the chamber, not the speaker."""
    return bool(REACTION_PATTERN.search(column))


def student_columns(header: list[str]) -> tuple[list[str], list[str]]:
    """(surface columns, other numeric columns) of `header` usable by the student."""
    surface = [c for c in SURFACE_COLS if c in header and not is_reaction(c)]
    other = [c for c in header if c.startswith(PREFIXES) and not is_reaction(c)
             and c not in DUPLICATE_COLS]
    return surface, other


def english_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean array, True for English-language parliaments (others count as non-English)."""
    if "source" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df["source"].astype(str).isin(ENGLISH_SOURCES).to_numpy()


@dataclass
class StudentModel:
    """Per-axis LightGBM student with within-language standardised surface features.

    Attributes:
        surface_cols, other_cols: input columns (see module docstring).
        lang_stats: {"en"|"fr": {column: (mean, std)}} for the surface columns.
        models: {target: fitted LGBMRegressor} predicting the teacher z-score.
        z_stats: {target: (mean, std)} of out-of-fold student predictions, used to turn a
            raw prediction into a z-score independently of the batch being scored.
        output_scale: {target: (mean, std)} of the 0-1 output.
        params: LightGBM parameters.
        report: fit statistics, for documentation.
    """

    surface_cols: list[str] = field(default_factory=list)
    other_cols: list[str] = field(default_factory=list)
    lang_stats: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    z_stats: dict = field(default_factory=dict)
    output_scale: dict = field(default_factory=lambda: dict(OUTPUT_SCALE))
    params: dict = field(default_factory=lambda: dict(LGB_PARAMS))
    report: dict = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        """Names of the columns of the design matrix, in order."""
        return [*self.other_cols, *(f"{c}_zlang" for c in self.surface_cols), LANG_COL]

    def required_columns(self) -> list[str]:
        """Columns to read from the raw CSV to predict (plus `id` for the submission)."""
        return [config.ID_COL, "source", *self.surface_cols, *self.other_cols]

    def fit_language_stats(self, df: pd.DataFrame) -> StudentModel:
        """Learn mean/std of every surface column separately for English and non-English rows."""
        en = english_mask(df)
        self.lang_stats = {}
        for lang, mask in (("en", en), ("fr", ~en)):
            part = df.loc[mask, self.surface_cols].astype(float)
            sd = part.std().replace(0.0, 1.0).fillna(1.0)
            self.lang_stats[lang] = {c: (float(part[c].mean()), float(sd[c]))
                                     for c in self.surface_cols}
        return self

    def design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """float32 matrix: raw other columns, within-language z of surface columns, English flag."""
        en = english_mask(df)
        surface = df[self.surface_cols].astype(float).to_numpy()
        mu = np.where(en[:, None], [self.lang_stats["en"][c][0] for c in self.surface_cols],
                      [self.lang_stats["fr"][c][0] for c in self.surface_cols])
        sd = np.where(en[:, None], [self.lang_stats["en"][c][1] for c in self.surface_cols],
                      [self.lang_stats["fr"][c][1] for c in self.surface_cols])
        other = df[self.other_cols].to_numpy(dtype=np.float32)
        return np.hstack([other, ((surface - mu) / sd).astype(np.float32),
                          en[:, None].astype(np.float32)])

    def fit(self, df: pd.DataFrame, teacher: pd.DataFrame,
            z_stats: dict | None = None) -> StudentModel:
        """Fit one booster per target column of `teacher` (aligned with `df` rows).

        `z_stats` should come from out-of-fold predictions; without it the in-sample
        prediction mean/std is used (slightly over-dispersed).
        """
        if not self.surface_cols and not self.other_cols:
            self.surface_cols, self.other_cols = student_columns(list(df.columns))
        self.fit_language_stats(df)
        x = self.design_matrix(df)
        for target in teacher.columns:
            self.models[target] = lgb.LGBMRegressor(**self.params).fit(
                x, teacher[target].to_numpy(dtype=float))
        if z_stats is None:
            raw = self.predict_raw(df)
            z_stats = {t: (float(raw[t].mean()), float(raw[t].std())) for t in raw.columns}
        self.z_stats = z_stats
        return self

    def predict_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw booster outputs (teacher scale), one column per target."""
        x = self.design_matrix(df)
        return pd.DataFrame({t: m.predict(x) for t, m in self.models.items()}, index=df.index)

    def predict_z(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predictions as z-scores, using the stored (batch-independent) statistics."""
        raw = self.predict_raw(df)
        return pd.DataFrame({t: (raw[t] - self.z_stats[t][0]) / self.z_stats[t][1]
                             for t in raw.columns}, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predictions on the 0-1 submission scale, clipped to [0, 1]."""
        z = self.predict_z(df)
        return pd.DataFrame({t: (self.output_scale[t][0] + self.output_scale[t][1] * z[t])
                             .clip(0.0, 1.0) for t in z.columns}, index=df.index)

    def importance(self, target: str, top: int = 15) -> pd.Series:
        """Top `top` features by total split gain for `target`, as a share of total gain."""
        booster = self.models[target].booster_
        gain = pd.Series(booster.feature_importance("gain"), index=self.feature_names)
        return (gain / gain.sum()).sort_values(ascending=False).head(top)

    def save(self, path: Path = STUDENT_FILE) -> None:
        """Persist the fitted student (self-contained)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = STUDENT_FILE) -> StudentModel:
        """Load a student saved with `save`."""
        return joblib.load(path)


def predict_file(model: StudentModel, path: Path, nrows: int | None = None,
                 chunksize: int = 50_000) -> pd.DataFrame:
    """Score a raw CSV in chunks; returns `id` + the 0-1 targets in file order."""
    parts = []
    for chunk in pd.read_csv(path, usecols=model.required_columns(), nrows=nrows,
                             chunksize=chunksize):
        pred = model.predict(chunk)
        pred.insert(0, config.ID_COL, chunk[config.ID_COL].to_numpy())
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)
