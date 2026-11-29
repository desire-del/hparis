# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Distant supervision student trained from scratch on teacher ensemble pseudo-labels.

Pseudo-labels come from `EnsembleScorer` (teacher) on an unlabeled balanced sample of train
speeches. Each speech receives a per-axis confidence weight combining:
- `sqrt(n_comp)`: number of available teacher components;
- `1 / (1 + z_std)`: agreement across component z-scores (lower dispersion = higher weight);
- `0.2 + 0.8 * hits / (hits + 5)`: NRC lexicon coverage of the speech.
Weights are normalised per parliament (mean 1) so French and English keep equal total mass.

The student is a scikit-learn Pipeline trained from scratch: multilingual TF-IDF (words 1-2
and `char_wb` 3-5) plus standardised `allowed_numeric_columns` (weighted by `num_weight` so
the 158 numeric columns do not drown out the L2-normalised TF-IDF block), followed by Ridge.
Output stays on the teacher 0-1 scale (clipped to `[0, 1]`).
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis.columns import GLOVE_PREFIX, allowed_numeric_columns
from hparis.ensemble import EnsembleScorer
from hparis.lexicon import NEEDED_COLS, nrc_hits

DISTANT_FILE = config.MODELS_DIR / "distant_student.joblib"


def pseudo_labels_and_weights(
    teacher: EnsembleScorer, df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute teacher pseudo-targets (0-1) and per-axis confidence weights."""
    comps = teacher.components(df)
    hits = nrc_hits(df)
    hit_factor = hits / (hits + 5.0)
    sources = df["source"].astype(str) if "source" in df.columns else pd.Series("__all__", df.index)

    preds: dict[str, pd.Series] = {}
    weights: dict[str, np.ndarray] = {}
    for target in config.TARGETS:
        z_cols = [
            (c[target] - teacher.stats[n][target][0]) / teacher.stats[n][target][1]
            for n, c in comps.items()
            if n in teacher.stats and np.isfinite(teacher.stats[n][target][1])
        ]
        z = pd.concat(z_cols, axis=1)
        mean_z = z.mean(axis=1, skipna=True)
        mu, sd = teacher.output_scale.get(target, teacher.stats["output"][target])
        preds[target] = (mu + sd * mean_z).clip(0.0, 1.0)

        n_comp = z.notna().sum(axis=1).to_numpy(dtype=float)
        z_std = z.std(axis=1, ddof=0, skipna=True).to_numpy(dtype=float)
        z_std = np.where(n_comp >= 2, z_std, 1.0)
        raw_w = (np.sqrt(n_comp) / (1.0 + z_std)) * (0.2 + 0.8 * hit_factor)

        w = np.empty_like(raw_w)
        for src in sources.unique():
            mask = (sources == src).to_numpy()
            w[mask] = raw_w[mask] / max(float(raw_w[mask].mean()), 1e-8)
        weights[target] = np.clip(w, 0.05, 5.0)
    return pd.DataFrame(preds, index=df.index), weights


def sample_train_distant(
    per_source: int, num_cols: list[str], chunksize: int = 50_000
) -> pd.DataFrame:
    """Memory-lean stratified sample of `x_train_final` with float32 numeric columns."""
    path = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    usecols = list(dict.fromkeys([config.ID_COL, "source", "date", config.TEXT_COL, *NEEDED_COLS, *num_cols]))
    dtypes = {c: np.float32 for c in num_cols}
    rng = np.random.default_rng(config.SEED)
    parts = [
        chunk.sample(frac=0.08, random_state=int(rng.integers(1 << 31)))
        for chunk in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=chunksize)
    ]
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=config.SEED)
    del parts
    gc.collect()
    return df.groupby("source").head(per_source).reset_index(drop=True)


def _build_preprocessor(
    numeric_cols: list[str],
    min_df: int,
    max_df: float,
    max_features: int,
    num_weight: float,
) -> ColumnTransformer:
    """Multilingual TF-IDF (words 1-2 + char_wb 3-5) plus optional standardised numeric block."""
    tfidf = FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=max_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=min_df,
                    max_df=max_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    blocks = [("text", tfidf, config.TEXT_COL)]
    weights = {"text": 1.0}
    if numeric_cols:
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        blocks.append(("num", num_pipe, numeric_cols))
        weights["num"] = num_weight
    return ColumnTransformer(blocks, transformer_weights=weights, sparse_threshold=0.8)


@dataclass
class DistantStudent:
    """TF-IDF + allowed numeric columns Ridge student trained on teacher pseudo-labels."""

    alpha: float = 10.0
    num_weight: float = 0.05
    use_numeric: bool = True
    min_df: int = 10
    max_df: float = 0.9
    max_features: int = 30_000
    numeric_cols: list[str] = field(default_factory=list)
    preprocessor: ColumnTransformer | None = None
    regressors: dict[str, Ridge] = field(default_factory=dict)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build input frame with clean text and any missing numeric columns filled as NaN."""
        data: dict[str, object] = {config.TEXT_COL: df[config.TEXT_COL].fillna("").astype(str)}
        for col in self.numeric_cols:
            data[col] = df[col].to_numpy(dtype=np.float32) if col in df.columns else np.nan
        return pd.DataFrame(data, index=df.index)

    def fit(self, df: pd.DataFrame, teacher: EnsembleScorer | None = None) -> DistantStudent:
        """Fit shared preprocessor and one Ridge regressor per axis on teacher pseudo-labels."""
        teacher = teacher or EnsembleScorer.load()
        y_pseudo, weights = pseudo_labels_and_weights(teacher, df)
        # GloVe columns stay out of this student: it was built and validated without them,
        # before the 28/11 decision that allows them elsewhere (hparis.columns).
        self.numeric_cols = ([c for c in allowed_numeric_columns(df) if not c.startswith(GLOVE_PREFIX)]
                             if self.use_numeric else [])
        self.preprocessor = _build_preprocessor(
            self.numeric_cols, self.min_df, self.max_df, self.max_features, self.num_weight
        )
        X = self.preprocessor.fit_transform(self._prepare(df))
        self.regressors = {
            target: Ridge(alpha=self.alpha, solver="lsqr", tol=1e-3).fit(
                X, y_pseudo[target].to_numpy(dtype=float), sample_weight=weights[target]
            )
            for target in config.TARGETS
        }
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict valence and arousal on the 0-1 scale (handles missing numeric columns)."""
        if self.preprocessor is None or not self.regressors:
            raise RuntimeError("DistantStudent must be fitted (or loaded) before predict")
        X = self.preprocessor.transform(self._prepare(df))
        out = {
            target: np.clip(self.regressors[target].predict(X), 0.0, 1.0)
            for target in config.TARGETS
        }
        return pd.DataFrame(out, index=df.index)

    def needed_columns(self) -> list[str]:
        """Columns required at inference time (excludes GloVe and reaction columns)."""
        return list(dict.fromkeys([config.ID_COL, config.TEXT_COL, *NEEDED_COLS, *self.numeric_cols]))

    def save(self, path=DISTANT_FILE) -> None:
        """Persist the fitted student with joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path=DISTANT_FILE) -> DistantStudent:
        """Load a fitted student from disk."""
        return joblib.load(path)


@dataclass
class DistantCombo:
    """Equal-weight average of the teacher ensemble and the distant student."""

    teacher: EnsembleScorer
    student: DistantStudent
    student_weight: float = 0.5

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Blend teacher and student predictions on the 0-1 scale."""
        w = self.student_weight
        return (1.0 - w) * self.teacher.predict(df) + w * self.student.predict(df)

    def needed_columns(self) -> list[str]:
        """Columns required for both teacher and student inference."""
        return self.student.needed_columns()

    @classmethod
    def load(cls, student_path=DISTANT_FILE) -> DistantCombo:
        """Load both teacher ensemble and distant student from models/."""
        return cls(teacher=EnsembleScorer.load(), student=DistantStudent.load(student_path))
