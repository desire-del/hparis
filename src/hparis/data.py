# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Data loading helpers. Prefer parquet (run `make parquet` once)."""
from __future__ import annotations

import pandas as pd

from hparis import config


def load(name: str, columns: list[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load a dataset by name (e.g. 'x_train_final'), parquet first, CSV fallback."""
    pq = config.DATA_PROCESSED / f"{name}.parquet"
    if pq.exists():
        df = pd.read_parquet(pq, columns=columns)
        return df.head(nrows) if nrows else df
    return pd.read_csv(config.DATA_RAW / f"{name}.csv", usecols=columns, nrows=nrows)


def load_train(sample: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (X_train, y_train) aligned on id.

    `sample` draws N random rows. Never take the first N rows: the train file is sorted by
    source then date, so they would all come from one parliament (see docs/DATA_AUDIT.md).
    """
    X = load(config.TRAIN_FILE)
    if sample:
        X = X.sample(n=min(sample, len(X)), random_state=config.SEED).sort_index()
    y = pd.read_csv(config.Y_TRAIN_FILE)
    df = X.merge(y, on=config.ID_COL, how="inner")
    return df.drop(columns=config.TARGETS), df[[config.ID_COL, *config.TARGETS]]


def load_test(nrows: int | None = None) -> pd.DataFrame:
    return load(config.TEST_FILE, nrows=nrows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All numeric engineered features (excludes id/text/date/source)."""
    return [
        c for c in df.columns
        if c not in config.NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
