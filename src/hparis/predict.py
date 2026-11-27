# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Predict on the test set and write a submission matching y_test_zero.csv.

    python -m hparis.predict --model-path models/lgbm.joblib
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from hparis import config
from hparis.data import load_test
from hparis.features import build_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    args = p.parse_args()

    bundle = joblib.load(args.model_path)
    X = build_features(load_test())
    preds = bundle["model"].predict(X[bundle["features"]].fillna(0).to_numpy())

    sub = pd.DataFrame(preds, columns=config.TARGETS)
    sub.insert(0, config.ID_COL, X[config.ID_COL].to_numpy())

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[config.ID_COL])
    sub = template.merge(sub, on=config.ID_COL, how="left")
    assert sub[config.TARGETS].notna().all().all(), "missing predictions for some ids"

    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = config.SUBMISSIONS_DIR / f"{Path(args.model_path).stem}_{stamp}.csv"
    sub.to_csv(out, index=False)
    print(f"submission -> {out} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
