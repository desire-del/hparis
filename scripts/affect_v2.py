# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Human-anchored affect transfer V2: arousal = arousal model + emotional intensity.

Same pipeline as scripts/affect_transfer.py (M1, leaderboard V 0.43 / A 0.34), one idea:

Arousal and valence are linked by a V shape: arousal rises when valence moves away from
neutral (EmoBank: corr(A, |V - mean|) = 0.50, while the TF-IDF arousal model only reaches
0.32 on held-out sentences). Valence ratings are more reliable than arousal ratings, so a
model trained on the intensity I = |V - mean| learns the shared part of arousal from
cleaner labels. The text model is fitted on three targets (V, A, I) and the arousal score
is the combination of A_hat and I_hat whose weights are fitted out-of-fold on EmoBank
train+dev. Held-out EmoBank test is reported once.

EN speeches: sentence chunks, word-weighted mean. FR speeches: LightGBM bridge on the
columns computed on the English translation (as M1), spread = bridge fidelity x EN spread.
Output on the M1 calibration (V 0.491 +- 0.083, A 0.4591 +- 0.0566), so the leaderboard
difference with M1 measures the ranking only. Prints aggregates only, never text.

    python scripts/affect_v2.py              # ~15 min
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from hparis import config
from hparis.cv import make_folds
from hparis.data import load
from hparis.emobank import build_model, load_emobank
from hparis.validity import reaction_report

ID, TEXT, TARGETS = config.ID_COL, config.TEXT_COL, config.TARGETS
EN = ("uk_commons", "us_congress")
SCALE = {TARGETS[0]: (0.491, 0.083), TARGETS[1]: (0.4591, 0.0566)}   # = m1_affect
ALPHAS = [1.0, 3.0, 10.0]
CACHE = config.DATA_PROCESSED / "affect_v2_raw.parquet"
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.0f}s] {msg}", flush=True)


def load_affect_transfer():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "affect_transfer", config.ROOT / "scripts" / "affect_transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_teacher(eb: pd.DataFrame) -> tuple[object, np.ndarray, float, dict]:
    """Ridge on (V, A, I); arousal weights fitted out-of-fold on train+dev."""
    trd = eb[eb.split != "test"].reset_index(drop=True)
    te = eb[eb.split == "test"].reset_index(drop=True)
    centre = float(trd.V.mean())
    for d in (trd, te):
        d["I"] = (d.V - centre).abs()
    cols = ["V", "A", "I"]
    dev = trd.split == "dev"
    scores = {}
    for a in ALPHAS:
        p = build_model(a).fit(trd.text[~dev], trd.loc[~dev, cols].to_numpy()).predict(
            trd.text[dev])
        scores[a] = float(np.mean([spearmanr(trd.loc[dev, c], p[:, k]).statistic
                                   for k, c in enumerate(cols)]))
    alpha = max(scores, key=scores.get)
    oof = np.zeros((len(trd), 3))
    for tr_i, va_i in KFold(5, shuffle=True, random_state=config.SEED).split(trd):
        oof[va_i] = build_model(alpha).fit(trd.text[tr_i], trd.loc[tr_i, cols].to_numpy()) \
            .predict(trd.text[va_i])
    lr = LinearRegression().fit(oof[:, 1:3], trd.A)
    w = lr.coef_
    model = build_model(alpha).fit(trd.text, trd[cols].to_numpy())
    p = model.predict(te.text)
    a_star = p[:, 1:3] @ w

    def s(y, x):
        return round(float(spearmanr(y, x).statistic), 3)

    report = {"alpha": alpha, "arousal_weights_A_I": np.round(w, 3).tolist(),
              "test_spearman": {"V": s(te.V, p[:, 0]), "A_hat": s(te.A, p[:, 1]),
                                "I_hat_vs_A": s(te.A, p[:, 2]), "I_hat_vs_I": s(te.I, p[:, 2]),
                                "A_star": s(te.A, a_star)}}
    return model, w, centre, report


def bridge(train_x, train_y, test_x, folds) -> tuple[np.ndarray, float]:
    params = {"n_estimators": 800, "learning_rate": 0.05, "num_leaves": 63,
              "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "verbose": -1, "random_state": config.SEED}
    oof = np.zeros(len(train_y))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        oof[va] = lgb.LGBMRegressor(**params).fit(train_x[tr], train_y[tr]).predict(train_x[va])
    r = float(np.corrcoef(oof, train_y)[0, 1])
    pred = lgb.LGBMRegressor(**params).fit(train_x, train_y).predict(test_x)
    return pred, r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-sample", type=int, default=300_000)
    args = p.parse_args()
    at = load_affect_transfer()

    teacher, w, _centre, report = fit_teacher(load_emobank())
    log(f"EmoBank teacher: {json.dumps(report)}")

    test = load(config.TEST_PREP)
    bcols = at.bridge_columns(list(test.columns))
    train = load(config.TRAIN_PREP, columns=[ID, TEXT, "source", *bcols])
    train = train[train["source"].isin(EN)]
    train = train.sample(n=min(args.train_sample, len(train)), random_state=config.SEED)
    log(f"bridge features {len(bcols)} | EN train sample {len(train):,}")

    def score(texts: pd.Series) -> np.ndarray:
        raw = at.chunk_scores(teacher, texts)                   # V, A, I (EmoBank units)
        return np.column_stack([raw[:, 0], raw[:, 1:3] @ w, raw[:, 1], raw[:, 2]])

    en_tr = score(train[TEXT])
    is_en = test["source"].isin(EN).to_numpy()
    out = np.full((len(test), 4), np.nan)
    out[is_en] = score(test.loc[is_en, TEXT])
    log("teacher scored (EN train sample + EN test)")

    folds = make_folds(train[TEXT].reset_index(drop=True))
    xtr = train[bcols].to_numpy(dtype=np.float32)
    xfr = test.loc[~is_en, bcols].to_numpy(dtype=np.float32)
    fidelity = {}
    for j, name in enumerate(["V", "A_star", "A_hat", "I_hat"]):
        fr, r = bridge(xtr, en_tr[:, j], xfr, folds)
        out[~is_en, j] = fr.mean() + r * np.nanstd(out[is_en, j]) * (fr - fr.mean()) / fr.std()
        fidelity[name] = round(r, 3)
    log(f"bridge fidelity (OOF corr with teacher on EN): {fidelity}")
    raw = pd.DataFrame(out, columns=["V", "A_star", "A_hat", "I_hat"])
    raw.insert(0, ID, test[ID].to_numpy())
    raw.to_parquet(CACHE, index=False)

    sub = pd.DataFrame({ID: test[ID].to_numpy()})
    m1 = pd.read_csv(config.SUBMISSIONS_DIR / "keep" / "m1_affect_20261128_1531.csv")
    assert (m1[ID].to_numpy() == sub[ID].to_numpy()).all()
    for t, col in zip(TARGETS, ["V", "A_star"]):
        x = raw[col].to_numpy()
        mean, std = SCALE[t]
        sub[t] = mean + std * (x - x.mean()) / x.std()
    diag = {}
    for col in ["V", "A_star", "A_hat", "I_hat"]:
        x = raw[col].to_numpy()
        rep = reaction_report(x, test)
        diag[col] = {"corr_m1_V": round(float(np.corrcoef(x, m1[TARGETS[0]])[0, 1]), 3),
                     "corr_m1_A": round(float(np.corrcoef(x, m1[TARGETS[1]])[0, 1]), 3),
                     "corr_log_len": round(float(np.corrcoef(x, test["log_n_words"])[0, 1]), 3),
                     "auc_any_bal": round(float(rep["auc_any_bal"]), 4)}
    log(f"diagnostics: {json.dumps(diag)}")

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"affect2_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    log(f"-> {Path(path).relative_to(config.ROOT)} ({len(sub):,} rows)")


if __name__ == "__main__":
    main()
