# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Human-anchored affect transfer: EmoBank teacher -> English speeches -> French bridge.

    make affect      # needs `make preprocess` and EmoBank in data/external/; ~6 min

1. Teacher: `hparis.emobank` (TF-IDF + Ridge, from scratch, human V/A ratings).
2. English speeches: teacher on each sentence, word-weighted mean (`hparis.affect`).
3. French speeches: LightGBM learns teacher <- B/D/G/H columns (computed on the English
   translation of every speech) on English TRAIN speeches, then predicts French TEST
   speeches; their spread is cut to (bridge fidelity) x (English spread).
4. Mean and std of the output: --mean / --std (default: the team's target-scale estimate).
Prints aggregates only, never text. See docs/AFFECT_TRANSFER.md.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hparis import config
from hparis.affect import bridge_columns, chunk_scores, shrink_spread, to_scale
from hparis.cv import make_folds
from hparis.data import load
from hparis.emobank import MODEL_FILE

ID, TEXT, TARGETS = config.ID_COL, config.TEXT_COL, config.TARGETS
EN = ("uk_commons", "us_congress")
PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63,
          "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
          "colsample_bytree": 0.8, "verbose": -1, "random_state": config.SEED}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-sample", type=int, default=200_000)
    p.add_argument("--mean", type=float, nargs=2, default=(0.491, 0.4591), metavar=("V", "A"))
    p.add_argument("--std", type=float, nargs=2, default=(0.083, 0.0566), metavar=("V", "A"))
    args = p.parse_args()
    t0 = time.perf_counter()

    teacher = joblib.load(MODEL_FILE)["model"]
    test = load(config.TEST_PREP)
    bcols = bridge_columns(list(test.columns))
    train = load(config.TRAIN_PREP, columns=[ID, TEXT, "source", *bcols])
    train = train[train["source"].isin(EN)]
    train = train.sample(n=min(args.train_sample, len(train)), random_state=config.SEED)
    print(f"bridge features: {len(bcols)} | EN train sample {len(train):,}")

    teach_tr = chunk_scores(teacher, train[TEXT])
    is_en = test["source"].isin(EN).to_numpy()
    out = np.full((len(test), len(TARGETS)), np.nan)
    out[is_en] = chunk_scores(teacher, test.loc[is_en, TEXT])
    print(f"teacher scored in {time.perf_counter() - t0:.0f}s")

    folds = make_folds(train[TEXT].reset_index(drop=True))
    xtr = train[bcols].to_numpy(dtype=np.float32)
    xfr = test.loc[~is_en, bcols].to_numpy(dtype=np.float32)
    for j, t in enumerate(TARGETS):
        oof = np.zeros(len(train))
        for k in np.unique(folds):
            tr, va = folds != k, folds == k
            oof[va] = lgb.LGBMRegressor(**PARAMS).fit(xtr[tr], teach_tr[tr, j]).predict(xtr[va])
        fidelity = float(np.corrcoef(oof, teach_tr[:, j])[0, 1])
        fr = lgb.LGBMRegressor(**PARAMS).fit(xtr, teach_tr[:, j]).predict(xfr)
        out[~is_en, j] = shrink_spread(fr, float(np.std(out[is_en, j])), fidelity)
        print(f"{t[:7]}: bridge fidelity (OOF corr with teacher, EN) {fidelity:.3f}")

    sub = pd.DataFrame({ID: test[ID].to_numpy()})
    for j, t in enumerate(TARGETS):
        sub[t] = to_scale(out[:, j], args.mean[j], args.std[j])
        by = pd.Series(out[:, j]).groupby(test["source"].to_numpy()).std().round(3).to_dict()
        print(f"{t[:7]}: raw std by parliament {by}")
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[TARGETS].notna().all().all(), "missing predictions"
    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    path = config.SUBMISSIONS_DIR / f"affect_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(sub):,} rows, "
          f"{time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
