# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Train and save the distant-supervision student on a balanced sample of train speeches.

Kept apart from distant.py so the pickled class is `hparis.distant.DistantStudent`.

    python -m hparis.distant_fit                     # 10,000 speeches per parliament
    python -m hparis.distant_fit --per-source 10000 --cv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis import config
from hparis.columns import allowed_numeric_columns
from hparis.distant import (
    DISTANT_FILE,
    DistantStudent,
    pseudo_labels_and_weights,
    sample_train_distant,
)
from hparis.ensemble import EnsembleScorer
from hparis.groups import group_folds


def _lin_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    a, b = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ma, mb = a.mean(), b.mean()
    cov = np.mean((a - ma) * (b - mb))
    denom = a.var() + b.var() + (ma - mb) ** 2
    return float(2.0 * cov / denom) if denom > 0 else 0.0


def main() -> None:
    """Sample train speeches, optionally run GroupKFold CV, fit and save the student."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-source", type=int, default=10_000)
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--num-weight", type=float, default=0.05)
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--cv", action="store_true", help="report 5-fold GroupKFold OOF vs pseudo-labels")
    args = p.parse_args()

    t0 = time.perf_counter()
    header = pd.read_csv(config.DATA_RAW / f"{config.TRAIN_FILE}.csv", nrows=5)
    num_cols = [] if args.text_only else allowed_numeric_columns(header)
    df = sample_train_distant(args.per_source, num_cols)
    teacher = EnsembleScorer.load()

    if args.cv:
        y_pseudo, _ = pseudo_labels_and_weights(teacher, df)
        oof = pd.DataFrame(index=df.index, columns=config.TARGETS, dtype=float)
        for tr, va in group_folds(df, n_splits=config.N_FOLDS):
            fold_model = DistantStudent(
                alpha=args.alpha, num_weight=args.num_weight, use_numeric=not args.text_only
            ).fit(df.iloc[tr], teacher=teacher)
            oof.loc[df.index[va]] = fold_model.predict(df.iloc[va])
        for target in config.TARGETS:
            rho = float(spearmanr(y_pseudo[target], oof[target]).statistic)
            ccc = _lin_ccc(y_pseudo[target].to_numpy(), oof[target].to_numpy())
            print(f"OOF {target}: Spearman={rho:.4f}, CCC={ccc:.4f}")

    student = DistantStudent(
        alpha=args.alpha, num_weight=args.num_weight, use_numeric=not args.text_only
    ).fit(df, teacher=teacher)
    config.MODELS_DIR.mkdir(exist_ok=True)
    student.save(DISTANT_FILE)
    print(f"fitted on {len(df)} speeches in {time.perf_counter() - t0:.1f}s -> {DISTANT_FILE}")


if __name__ == "__main__":
    main()
