# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Plugin interface: an emotion instrument is any file of (id, valence, arousal) predictions.

Nothing here trains or changes a model. To analyse another existing model, add one line to
`REGISTRY` (or pass a path): the Task 2 methodology stays identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hparis import config

SUB = config.SUBMISSIONS_DIR
V_COL, A_COL = config.TARGETS


@dataclass(frozen=True)
class Instrument:
    name: str
    path: Path
    family: str


REGISTRY = {
    "final": Instrument("final", SUB / "final_20261129_1023.csv",
                        "stack m1+xview (V) / m1+xview+textlex+intensity (A)"),
    "m1_affect": Instrument("m1_affect", SUB / "keep" / "m1_affect_20261128_1531.csv",
                            "EmoBank-anchored transfer (TF-IDF ridge + FR bridge)"),
    "rank_xview": Instrument("rank_xview", SUB / "keep" / "rank_xview_20261128_1850.csv",
                             "pairwise ranking MLP, cross-view"),
    "textlex": Instrument("textlex", SUB / "keep" / "textlex_20261128_1235.csv",
                          "learned lexicon, cross-fitted"),
    "hmvat_T4": Instrument("hmvat_T4", SUB / "hmvat_T4_s42_teamS2_20261129_1135.csv",
                           "feature + text Transformer from scratch"),
}


def load(name_or_path: str | Path) -> pd.DataFrame:
    """Return a frame (id, valence, arousal) for a registered instrument or any CSV path."""
    inst = REGISTRY.get(str(name_or_path))
    path = inst.path if inst else Path(name_or_path)
    df = pd.read_csv(path, usecols=[config.ID_COL, V_COL, A_COL], dtype={V_COL: "float32",
                                                                          A_COL: "float32"})
    return df.rename(columns={V_COL: "valence", A_COL: "arousal"})
