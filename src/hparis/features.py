# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Feature engineering. Owner: Features team (see docs/SPRINT_PLAN.md).

Add new features as small functions `df -> df` and register them in FEATURE_STEPS.
"""
from __future__ import annotations

import pandas as pd


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        df = df.assign(year=d.dt.year, month=d.dt.month, dayofweek=d.dt.dayofweek)
    return df


def add_source_encoding(df: pd.DataFrame) -> pd.DataFrame:
    if "source" in df.columns:
        df = df.assign(source_cat=df["source"].astype("category").cat.codes)
    return df


FEATURE_STEPS = [add_date_features, add_source_encoding]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    for step in FEATURE_STEPS:
        df = step(df)
    return df
