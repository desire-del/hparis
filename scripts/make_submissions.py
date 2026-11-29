# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Build the 3 candidate submissions of docs/LEXIQUE_APPRIS.md, with the SAME calibration.

    make submissions3      # needs `make preprocess`; ~6 min, ~8 GB RAM

1. `nrc_raw`  : NRC speech mean as provided (speeches without NRC word: parliament mean);
2. `shrink`   : empirical-Bayes shrinkage towards the parliament mean (hparis.lexicon);
3. `textlex`  : lexicon learned on the original text, cross-fitted (hparis.textlex).

Every candidate is mapped to the mean and standard deviation of the raw NRC mean on the
test speeches that have NRC words, so their leaderboard CCC differs only through the
ranking. Writes submissions/<name>_<stamp>.csv (gitignored) and the uncalibrated lexicon
scores to data/processed/textlex_scores.parquet. Prints aggregates only, never text.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.data import load
from hparis.evaluate import calibrate
from hparis.lexicon import AXES, NRCShrinkage
from hparis.textlex import NEEDED_COLS, cross_fit_predict

ID, TARGETS = config.ID_COL, config.TARGETS


def write(name: str, pred: pd.DataFrame, ids: np.ndarray, stamp: str) -> None:
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    sub = pd.DataFrame(pred[TARGETS].to_numpy(), columns=TARGETS)
    sub.insert(0, ID, ids)
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[TARGETS].notna().all().all(), f"{name}: missing predictions"
    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    path = config.SUBMISSIONS_DIR / f"{name}_{stamp}.csv"
    sub.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(sub):,} rows)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--alpha", type=float, default=3.0)
    args = p.parse_args()

    cols = [ID, *NEEDED_COLS]
    train, test = load(config.TRAIN_PREP, columns=cols), load(config.TEST_PREP, columns=cols)
    ids = test[ID].to_numpy()

    shrink = NRCShrinkage().fit(train)
    raw = pd.DataFrame(index=test.index)
    for target, (mean_col, _) in AXES.items():
        mu = test["source"].map(lambda s, t=target: shrink.params[t][s]["mu"])
        raw[target] = test[mean_col].where(test["nrc_no_hit"] == 0, mu)

    both = pd.concat([train, test], ignore_index=True)
    lex = cross_fit_predict(both, n_folds=args.folds, alpha=args.alpha)
    lex_test = lex.iloc[len(train):].set_axis(test.index)
    pd.concat([both[[ID, "source"]], lex], axis=1).to_parquet(
        config.DATA_PROCESSED / "textlex_scores.parquet", index=False)

    candidates = {"nrc_raw": raw, "shrink": shrink.predict(test), "textlex": lex_test}
    has_words = test["nrc_no_hit"] == 0
    ref = {t: (test.loc[has_words, AXES[t][0]].mean(), test.loc[has_words, AXES[t][0]].std(ddof=0))
           for t in TARGETS}

    print("\nUncalibrated std | correlation with nrc_raw (test)")
    for t in TARGETS:
        print(f"  {t}: target scale mean={ref[t][0]:.3f} std={ref[t][1]:.3f}")
        for name, c in candidates.items():
            print(f"    {name:8s} std={c[t].std(ddof=0):.4f}  corr={np.corrcoef(c[t], raw[t])[0, 1]:.3f}"
                  f"  corr(shrink)={np.corrcoef(c[t], candidates['shrink'][t])[0, 1]:.3f}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    for name, c in candidates.items():
        cal = pd.DataFrame({t: calibrate(c[t].to_numpy(), *ref[t]) for t in TARGETS})
        write(name, cal, ids, stamp)


if __name__ == "__main__":
    main()
