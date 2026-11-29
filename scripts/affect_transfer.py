# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Human-anchored affect transfer: EmoBank teacher -> English speeches -> French bridge.

    python -m hparis.emobank train          # teacher (TF-IDF + Ridge, from scratch)
    python scripts/affect_transfer.py       # ~10 min; candidate in submissions/

Supervision comes from human valence / arousal ratings (EmoBank), not from NRC.

1. Teacher: `hparis.emobank` model, trained from scratch on EmoBank sentences.
2. English speeches (UK Commons, US Congress) are split into sentences; each sentence is
   scored, and the speech score is the word-weighted mean of its sentences (same idea as
   the target name, `*_chunks_weighted_mean`).
3. French speeches cannot be read by an English text model. The provided families B, D, G
   and H were computed on the English translation of EVERY speech, so they are a common
   space: LightGBM learns teacher score <- B/D/G/H on a sample of English TRAIN speeches,
   then predicts the French TEST speeches. E[T | features] is naturally less spread out than
   T, in proportion to how well the features reproduce the teacher: noisier French scores
   get a smaller spread, as they should for a pooled correlation.
4. One global affine calibration (default: textlex mean and std, or --std from the scale
   probe). Prints aggregates only, never text.
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hparis import config
from hparis.cv import make_folds
from hparis.data import load
from hparis.emobank import MODEL_FILE

ID, TEXT, TARGETS = config.ID_COL, config.TEXT_COL, config.TARGETS
EN = ("uk_commons", "us_congress")
SENT = re.compile(r"(?<=[.!?;])\s+")
# Default calibration = the textlex submission (raw NRC mean on test), V then A.
REF = {TARGETS[0]: (0.5643, 0.0739), TARGETS[1]: (0.4591, 0.0566)}


def bridge_columns(cols: list[str]) -> list[str]:
    """Families computed on the English translation of every speech (dictionary)."""
    return [c for c in cols if c.startswith(("nrc_", "glove_mean_", "en_", "ctx_"))]


def chunk_scores(model, texts: pd.Series) -> np.ndarray:
    """Word-weighted mean of sentence scores, per speech (n x 2, EmoBank 1-5 scale)."""
    sents, owner, weight = [], [], []
    for i, t in enumerate(texts.fillna("").astype(str).to_numpy()):
        parts = [s for s in SENT.split(t) if s.strip()] or [t]
        for s in parts:
            sents.append(s)
            owner.append(i)
            weight.append(max(len(s.split()), 1))
    pred = model.predict(pd.Series(sents))
    w = np.asarray(weight, dtype=float)
    owner = np.asarray(owner)
    num = np.zeros((len(texts), pred.shape[1]))
    for j in range(pred.shape[1]):
        num[:, j] = np.bincount(owner, weights=w * pred[:, j], minlength=len(texts))
    den = np.bincount(owner, weights=w, minlength=len(texts))
    return num / den[:, None]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-sample", type=int, default=200_000)
    p.add_argument("--std", type=float, nargs=2, metavar=("V", "A"), default=None,
                   help="calibration std (e.g. sqrt(S) from scripts/scale_probe.py)")
    args = p.parse_args()
    t0 = time.perf_counter()

    teacher = joblib.load(MODEL_FILE)["model"]
    test = load(config.TEST_PREP)
    bcols = bridge_columns(list(test.columns))
    train = load(config.TRAIN_PREP, columns=[ID, TEXT, "source", *bcols])
    train = train[train["source"].isin(EN)]
    train = train.sample(n=min(args.train_sample, len(train)), random_state=config.SEED)
    print(f"bridge features: {len(bcols)} | EN train sample {len(train):,}")

    # 1-2. teacher on English speeches, by sentence chunks
    en_tr = chunk_scores(teacher, train[TEXT])
    is_en = test["source"].isin(EN).to_numpy()
    out = np.full((len(test), 2), np.nan)
    out[is_en] = chunk_scores(teacher, test.loc[is_en, TEXT])
    print(f"teacher scored in {time.perf_counter() - t0:.0f}s")

    # 3. bridge: features computed on the English translation -> teacher score
    folds = make_folds(train[TEXT].reset_index(drop=True))
    xtr = train[bcols].to_numpy(dtype=np.float32)
    params = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63,
              "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "verbose": -1, "random_state": config.SEED}
    for j, t in enumerate(TARGETS):
        oof = np.zeros(len(train))
        for k in np.unique(folds):
            tr, va = folds != k, folds == k
            oof[va] = lgb.LGBMRegressor(**params).fit(xtr[tr], en_tr[tr, j]).predict(xtr[va])
        r = np.corrcoef(oof, en_tr[:, j])[0, 1]
        model = lgb.LGBMRegressor(**params).fit(xtr, en_tr[:, j])
        fr = model.predict(test.loc[~is_en, bcols].to_numpy(dtype=np.float32))
        # Domain shift inflates the French spread; reliability says it should be r * EN.
        out[~is_en, j] = fr.mean() + r * np.nanstd(out[is_en, j]) * (fr - fr.mean()) / fr.std()
        en_bridge = model.predict(test.loc[is_en, bcols].to_numpy(dtype=np.float32))
        print(f"{t[:7]}: bridge fidelity on EN (OOF corr with teacher) {r:.3f}; "
              f"EN test corr(bridge, teacher) {np.corrcoef(en_bridge, out[is_en, j])[0, 1]:.3f}")

    # 4. global calibration + diagnostics
    sub = pd.DataFrame({ID: test[ID].to_numpy()})
    tl = pd.read_csv(max(config.SUBMISSIONS_DIR.glob("textlex_*.csv")))
    for j, t in enumerate(TARGETS):
        mean, std = REF[t]
        if args.std:
            std = args.std[j]
        x = out[:, j]
        sub[t] = mean + std * (x - x.mean()) / x.std()
        nrc = test["nrc_V_mean" if j == 0 else "nrc_A_mean"].to_numpy()
        by = {s: (round(float(np.std(x[g])), 3),
                  round(float(np.corrcoef(x[g], tl[t].to_numpy()[g])[0, 1]), 2),
                  round(float(np.corrcoef(x[g], nrc[g])[0, 1]), 2))
              for s, g in test.groupby("source").groups.items()}
        print(f"{t[:7]} (raw std, corr textlex, corr NRC) by parliament: {by}")
        print(f"   overall corr textlex {np.corrcoef(sub[t], tl[t])[0, 1]:.3f}")

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"affect_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(sub):,} rows) in "
          f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
