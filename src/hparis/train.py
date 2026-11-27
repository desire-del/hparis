# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Train a model with K-fold CV and save it.

    python -m hparis.train --model lgbm --sample 100000
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np

from hparis import config
from hparis.cv import make_folds
from hparis.data import feature_columns, load_train
from hparis.evaluate import score
from hparis.features import build_features
from hparis.models import get_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ridge")
    p.add_argument("--sample", type=int, default=None, help="use first N rows (fast iteration)")
    args = p.parse_args()

    X, y = load_train(sample=args.sample)
    X = build_features(X)
    cols = feature_columns(X)
    Xv, yv = X[cols].fillna(0).to_numpy(), y[config.TARGETS].to_numpy()

    # Grouped by exact text, like the official split (plain KFold leaks duplicates).
    folds = make_folds(X[config.TEXT_COL])
    oof = np.zeros_like(yv, dtype=float)
    for fold in range(config.N_FOLDS):
        tr, va = folds != fold, folds == fold
        m = get_model(args.model).fit(Xv[tr], yv[tr])
        oof[va] = m.predict(Xv[va])
        print(f"fold {fold}: {score(yv[va], oof[va])}")

    cv = score(yv, oof)
    print("CV:", json.dumps(cv, indent=2))

    model = get_model(args.model).fit(Xv, yv)
    config.MODELS_DIR.mkdir(exist_ok=True)
    out = config.MODELS_DIR / f"{args.model}.joblib"
    joblib.dump({"model": model, "features": cols, "cv": cv}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
