# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Take valence from one submission and arousal from another, joined on id (not position).

    python scripts/combine_axes.py --valence submissions/rank_xview_20261128_1850.csv \
        --arousal submissions/m1_affect_20261128_1531.csv --name ref_xviewV_m1A

Each axis is copied unchanged (values and scale); the output follows the template order.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config

ID, (V, A) = config.ID_COL, config.TARGETS


def combine(v_sub: pd.DataFrame, a_sub: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    for s in (v_sub, a_sub):
        assert s[ID].is_unique and set(s[ID]) == set(template[ID]), "ids differ from template"
    out = template[[ID]].merge(v_sub[[ID, V]], on=ID, how="left", validate="1:1")
    out = out.merge(a_sub[[ID, A]], on=ID, how="left", validate="1:1")
    assert np.isfinite(out[[V, A]].to_numpy()).all(), "missing or infinite predictions"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--valence", required=True)
    p.add_argument("--arousal", required=True)
    p.add_argument("--name", default="combined")
    args = p.parse_args()
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    out = combine(pd.read_csv(args.valence), pd.read_csv(args.arousal), template)
    path = config.SUBMISSIONS_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M}.csv"
    out.to_csv(path, index=False)
    print(f"V from {args.valence}, A from {args.arousal} -> {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
