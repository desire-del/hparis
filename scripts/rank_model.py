# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Pairwise ranking model (hparis.rankmodel) as the final predictor: 4 variants + ensemble.

    python scripts/rank_model.py                 # ~20-30 min, all FR + EN train speeches

| variant      | inputs                          | loss                          |
|--------------|---------------------------------|-------------------------------|
| rank         | all allowed columns             | ranking                       |
| rank_anchor  | all allowed columns             | ranking + lambda * NRC anchor |
| xview        | no nrc_/ctx_/expert column      | ranking                       |
| xview_anchor | no nrc_/ctx_/expert column      | ranking + lambda * NRC anchor |
| ensemble     | mean of the standardised scores of the best same-view and the best cross-view
|              | variant, per axis (best = held-out pair accuracy, an internal criterion)    |

A random 5 % of the train speeches is held out (with its own k-NN pairs) for the pair
accuracy. Diagnostics on test: correlation with the NRC anchor, textlex and the submitted
m1_affect (an external reference, used for reading only, never for training or selection).
Calibration: target scale of the previous candidates (`--calib target`), or the NRC scale
the anchor gives (`--calib self`, anchored variants only). Prints aggregates only, never text.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.columns import allowed_numeric_columns
from hparis.data import load
from hparis.rankmodel import ANCHORS, AXES, EXPERTS, RankMLP, input_columns, knn_pairs, preferences

ID, TARGETS = config.ID_COL, config.TARGETS
VARIANTS = {"rank": (False, False), "rank_anchor": (False, True),
            "xview": (True, False), "xview_anchor": (True, True)}  # (cross_view, anchor)
# Same target scale as the submitted m1_affect (V: team estimate; A: textlex scale).
TARGET_SCALE = [(0.491, 0.083), (0.4591, 0.0566)]


def robust_scaler(x: np.ndarray):
    med = np.nanmedian(x, axis=0)
    q1, q3 = np.nanpercentile(x, [25, 75], axis=0)
    sd = np.nanstd(x, axis=0)
    s = np.where(q3 - q1 > 0, (q3 - q1) / 1.349, np.where(sd > 0, sd, 1.0))
    return lambda z: np.clip(np.nan_to_num((z - med) / s), -5, 5).astype(np.float32)


def experts_of(df: pd.DataFrame):
    return [(df[[c for c, _ in EXPERTS[a]]].to_numpy(dtype=np.float32),
             np.array([s for _, s in EXPERTS[a]], dtype=np.float32)) for a in AXES]


def zcorr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--lam", type=float, default=0.5, help="anchor weight lambda")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--train-sample", type=int, default=None, help="debug only")
    p.add_argument("--calib", choices=["target", "self"], default="target")
    args = p.parse_args()
    t0 = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t0:5.0f}s] {msg}", flush=True)

    test = load(config.TEST_PREP)
    feats = allowed_numeric_columns(test)
    train = load(config.TRAIN_PREP, columns=["source", *feats])
    if args.train_sample:
        train = train.sample(n=args.train_sample, random_state=config.SEED)
    is_val = np.random.default_rng(config.SEED).random(len(train)) < args.val_frac
    tr, va = train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)
    del train
    glove = [c for c in feats if c.startswith("glove_mean_")]

    pairs = {}
    for name, df in (("train", tr), ("val", va)):
        i, j = knn_pairs(df[glove].to_numpy(dtype=np.float32), args.k, df["source"].to_numpy())
        r, c = preferences(experts_of(df), i, j)
        kept = (c > 0).any(1)
        pairs[name] = (i[kept], j[kept], r[kept], c[kept])
        log(f"{name}: {len(df):,} speeches, {len(i):,} k-NN pairs, kept V {(c[:, 0] > 0).mean():.0%}"
            f" A {(c[:, 1] > 0).mean():.0%}, mean confidence when kept "
            f"{c[:, 0][c[:, 0] > 0].mean():.2f} / {c[:, 1][c[:, 1] > 0].mean():.2f}")

    # Noisy numerical anchor: NRC mean, standardised on train, masked when NRC found no word.
    mu = np.array([tr[ANCHORS[a]].mean() for a in AXES])
    sd = np.array([tr[ANCHORS[a]].std() for a in AXES])
    anchor = ((tr[[ANCHORS[a] for a in AXES]].to_numpy(dtype=float) - mu) / sd)
    anchor[tr["nrc_no_hit"].to_numpy() == 1] = np.nan
    refs = {"anchor": test[[ANCHORS[a] for a in AXES]].to_numpy(dtype=float),
            **{k: pd.read_csv(max(config.SUBMISSIONS_DIR.glob(f"{k}_*.csv")))[TARGETS].to_numpy()
               for k in ("textlex", "m1_affect")}}

    scores, acc, rows = {}, {}, []
    for name in args.variants:
        cross_view, anchored = VARIANTS[name]
        cols = input_columns(feats, cross_view)
        log(f"== {name}: {len(cols)} inputs, lambda {args.lam if anchored else 0} ==")
        scaler = robust_scaler(tr[cols].to_numpy(dtype=np.float32))
        i, j, r, c = pairs["train"]
        model = RankMLP(len(cols), seed=config.SEED).fit(
            scaler(tr[cols].to_numpy(dtype=np.float32)), i, j, r, c, anchor=anchor,
            lam=args.lam if anchored else 0.0, epochs=args.epochs, log=log)
        vi, vj, vr, vc = pairs["val"]
        s_va = model.predict(scaler(va[cols].to_numpy(dtype=np.float32)))
        acc[name] = [float(np.mean(np.sign(s_va[vi, a] - s_va[vj, a])[vc[:, a] > 0]
                                   == vr[vc[:, a] > 0, a])) for a in range(len(AXES))]
        scores[name] = model.predict(scaler(test[cols].to_numpy(dtype=np.float32)))

    # Ensemble: per axis, best same-view + best cross-view variant by held-out pair accuracy.
    views = [[n for n in scores if VARIANTS[n][0] == cv] for cv in (False, True)]
    if all(views):
        picks = [[max(v, key=lambda n, a=a: acc[n][a]) for v in views] for a in range(len(AXES))]
        scores["ensemble"] = np.column_stack([
            np.mean([(scores[n][:, a] - scores[n][:, a].mean()) / scores[n][:, a].std()
                     for n in picks[a]], axis=0) for a in range(len(AXES))])
        acc["ensemble"] = [float("nan")] * len(AXES)
        log("ensemble = " + ", ".join(f"{ax}: {' + '.join(picks[a])}"
                                      for a, ax in enumerate(AXES)))

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (test[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    for name, s in scores.items():
        sub = template.copy()
        for a, (ax, t) in enumerate(zip(AXES, TARGETS, strict=True)):
            x = s[:, a]
            self_cal = args.calib == "self" and name in VARIANTS and VARIANTS[name][1]
            sub[t] = (mu[a] + sd[a] * x if self_cal
                      else TARGET_SCALE[a][0] + TARGET_SCALE[a][1] * (x - x.mean()) / x.std())
            src_means = test.assign(z=(x - x.mean()) / x.std()).groupby("source")["z"].mean()
            # Own scale is meaningful only when the anchor fixed it.
            own = name in VARIANTS and VARIANTS[name][1]
            rows.append({"variant": name, "axis": ax, "pair_acc": round(acc[name][a], 3),
                         "own_mean": round(mu[a] + sd[a] * x.mean(), 3) if own else None,
                         "own_std": round(sd[a] * x.std(), 3) if own else None,
                         **{f"corr_{k}": round(zcorr(x, v[:, a]), 3) for k, v in refs.items()},
                         "src_z": src_means.round(2).to_dict()})
        assert sub[TARGETS].notna().all().all(), "missing predictions"
        sub.to_csv(config.SUBMISSIONS_DIR / f"rank_{name}_{stamp}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(pd.DataFrame(rows).to_string(index=False))
    log(f"-> submissions/rank_<variant>_{stamp}.csv ({len(scores)} files, calib {args.calib})")


if __name__ == "__main__":
    main()
