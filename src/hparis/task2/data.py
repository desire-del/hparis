# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 corpus: the 372,812 test speeches (the only ones with scored predictions).

The official split is random and stratified by parliament and year (docs/DATA_AUDIT.md §2),
so the test set is a representative 30 % sample of the corpus. Cached under
data/processed/task2/ (gitignored): speech-level data never leaves the machine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hparis import config

CACHE = config.DATA_PROCESSED / "task2"
META_COLS = ["id", "clean_text", "source", "lang", "year", "date_parsed", "is_formula",
             "n_copies_norm", "text_norm", "log_n_words", "question_present",
             "exclamation_present", "native_applause_cue", "native_laughter_cue",
             "native_interruption_cue", "interruption_cue_present", "nrc_V_mean", "nrc_A_mean",
             "nrc_no_hit"]
GLOVE_COLS = [f"glove_mean_{i}" for i in range(50)]


def build() -> tuple[pd.DataFrame, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    meta_p, glove_p = CACHE / "base.parquet", CACHE / "glove.npy"
    if meta_p.exists() and glove_p.exists():
        return pd.read_parquet(meta_p), np.load(glove_p)
    src = config.DATA_PROCESSED / f"{config.TEST_PREP}.parquet"
    import pyarrow.parquet as pq
    names = pq.read_schema(src).names
    glove_cols = [c for c in names if c.startswith("glove_mean_")]
    df = pd.read_parquet(src, columns=META_COLS + glove_cols)
    glove = df[glove_cols].to_numpy(np.float32)
    df = df.drop(columns=glove_cols)
    df["n_words"] = np.expm1(df["log_n_words"]).round().astype("int32")
    df.to_parquet(meta_p)
    np.save(glove_p, glove)
    return df, glove
