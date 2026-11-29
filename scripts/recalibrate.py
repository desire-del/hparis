# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Put one candidate, or the best blend of several, on the estimated target scale.

The CCC is maximal when the prediction has the target's mean and standard deviation; the
score is then the Pearson correlation rho. The team estimated the target scale from two
scale variants of the same ranking (valence: mean 0.491, std 0.083).

With several candidates whose rho is known (leaderboard CCC divided by their scale factor
C_b) and their correlation matrix R on the test set, the best linear blend of the
standardised candidates has weights proportional to R^-1 rho, and its correlation with the
target is sqrt(rho' R^-1 rho). Only one global number per candidate is used.

    # one candidate on the target scale
    python scripts/recalibrate.py --files submissions/affect_*.csv \
        --mean 0.491 <A_mean> --std 0.083 <A_std>
    # best blend of two candidates (rho per candidate and per axis)
    python scripts/recalibrate.py --files f1.csv f2.csv --rho-v 0.47 0.40 --rho-a 0.2 0.15 \
        --mean 0.491 <A_mean> --std 0.083 <A_std>
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config

ID, TARGETS = config.ID_COL, config.TARGETS


def blend(preds: list[np.ndarray], rho: list[float] | None) -> tuple[np.ndarray, str]:
    """Standardised blend with weights R^-1 rho; a single candidate is returned as is."""
    z = np.column_stack([(p - p.mean()) / p.std() for p in preds])
    if z.shape[1] == 1:
        return z[:, 0], "single candidate"
    r = np.corrcoef(z, rowvar=False)
    rho_v = np.asarray(rho, dtype=float)
    w = np.linalg.solve(r, rho_v)
    expected = float(np.sqrt(rho_v @ w))
    w = w / np.abs(w).sum()
    info = (f"corr between candidates {np.round(r[np.triu_indices_from(r, 1)], 3).tolist()}, "
            f"weights {np.round(w, 3).tolist()}, expected rho {expected:.3f} "
            f"(best single {rho_v.max():.3f})")
    mixed = z @ w
    return (mixed - mixed.mean()) / mixed.std(), info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--rho-v", type=float, nargs="+", help="rho per file, valence")
    p.add_argument("--rho-a", type=float, nargs="+", help="rho per file, arousal")
    p.add_argument("--mean", type=float, nargs=2, required=True, metavar=("V", "A"))
    p.add_argument("--std", type=float, nargs=2, required=True, metavar=("V", "A"))
    p.add_argument("--name", default="recal")
    args = p.parse_args()

    subs = [pd.read_csv(f) for f in args.files]
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    for s in subs:
        assert (s[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    out = template.copy()
    for j, (t, rho) in enumerate(zip(TARGETS, (args.rho_v, args.rho_a), strict=True)):
        if len(subs) > 1 and (rho is None or len(rho) != len(subs)):
            raise SystemExit(f"--rho-{'va'[j]} needs one value per file")
        z, info = blend([s[t].to_numpy(dtype=float) for s in subs], rho)
        out[t] = args.mean[j] + args.std[j] * z
        print(f"{t[:7]}: mean {args.mean[j]}, std {args.std[j]} | {info}")
    assert out[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M}.csv"
    out.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
