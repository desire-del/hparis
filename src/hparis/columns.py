# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Column audit: which provided columns may be used as model inputs.

Team decisions:
- NRC VAD columns (`nrc_*`, `ctx_*`) are allowed: human-annotated lexicon, provided with the data.
- GloVe columns (`glove_mean_*`) are allowed (decision of 28/11, replacing the exclusion of
  27/11): they are columns computed and provided by the organisers in the dataset; we do not
  download or run any pretrained model ourselves (contest rules, Art. 7).
- Audience-reaction columns are excluded as *inputs*: they describe how the chamber reacted
  (applause, laughter, interruptions, bracketed stage directions), not what the speaker said.
  They stay available as an *external validation criterion* (see `validity.py`).
- Exact copies of another column are excluded (docs/DATA_AUDIT.md, check 16).
"""
from __future__ import annotations

import pandas as pd

from hparis import config

GLOVE_PREFIX = "glove_mean_"  # 50 provided columns, allowed since 28/11

REACTION_COLS = [
    "interruption_cue_present",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
    "native_bracketed_stage_density",
    "native_square_bracket_density",
]

# Identical to `nrc_A_fraction_above_060` on every row (data audit).
DUPLICATE_COLS = ["ctx_high_arousal_fraction"]


def excluded_columns(df: pd.DataFrame) -> list[str]:
    """Columns of `df` that must never be used as model inputs."""
    reactions = [c for c in REACTION_COLS if c in df.columns]
    duplicates = [c for c in DUPLICATE_COLS if c in df.columns]
    return reactions + duplicates


def allowed_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric engineered features allowed as inputs (no id/text/date/source, no excluded)."""
    banned = set(config.NON_FEATURE_COLS) | set(excluded_columns(df)) | set(config.TARGETS)
    return [
        c for c in df.columns
        if c not in banned and pd.api.types.is_numeric_dtype(df[c])
    ]
