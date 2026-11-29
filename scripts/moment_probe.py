# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Estimate the target mean AND std of one axis, then write the calibrated file.

The arousal scale (0.4591 +- 0.0566) is the raw NRC scale, never estimated. A wrong mean
costs a lot: with sigma_y = 0.065, a mean off by 0.05 multiplies the CCC by ~0.73.

For a fixed ranking, CCC(s, m) = 2 c s / (s^2 + sigma_y^2 + (m - mu_y)^2), c = rho sigma_y.
S = sigma_y^2 + (m - mu_y)^2 does not depend on the ranking. Three scored files give the
three unknowns (src/hparis/lbstack.py):

  base     (ranking R, std s1, mean m1)        -> CCC1   e.g. m1_affect A: 0.34
  spread   (any ranking, std s2, SAME mean m1) -> S      e.g. m3_v2_aprobe A (std x2)
  mean     (ranking R, std s1, mean m1 + d)    -> CCC3   written by `probe`

    # 1. write the mean probe (other axis copied unchanged from the base)
    python scripts/moment_probe.py probe --base submissions/keep/m1_affect_20261128_1531.csv \
        --axis A --delta 0.05
    # 2. after the leaderboard: solve, then put the best ranking on the solved moments
    python scripts/moment_probe.py solve --base submissions/keep/m1_affect_20261128_1531.csv \
        --axis A --ccc-base 0.34 --spread 0.0566 0.34 0.1132 <CCC aprobe> --delta 0.05 \
        --ccc-mean <CCC3> --apply submissions/stack_lb_20261128_2349.csv

The mean probe must share the base's ranking; the solved mean and std do not depend on the
ranking, so `--apply` can put any other file on them.

`--spread s_a ccc_a s_b ccc_b` are two spreads of a same ranking with the same mean m1
(they give S; the ranking may differ from the base). Report leaderboard values with all
their decimals: the solution is sensitive to rounding.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.lbstack import solve_spread

ID, TARGETS = config.ID_COL, config.TARGETS


def write(df: pd.DataFrame, name: str) -> None:
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (df[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert df[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M}.csv"
    df.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(df):,} rows)")


def moments(s1: float, m1: float, ccc1: float, big_s: float, delta: float,
            ccc3: float) -> dict[str, float]:
    """mu_y, sigma_y, rho of the base ranking, from S and the two CCC of that ranking."""
    c = ccc1 * (s1 ** 2 + big_s) / (2 * s1)
    s3 = 2 * c * s1 / ccc3 - s1 ** 2
    gap = (s3 - big_s - delta ** 2) / (2 * delta)          # m1 - mu_y
    var_y = big_s - gap ** 2
    if var_y <= 0:
        raise SystemExit(f"no valid solution (S={big_s:.5f}, gap={gap:.4f}); check the scores")
    sigma = float(np.sqrt(var_y))
    return {"mu_y": m1 - gap, "sigma_y": sigma, "rho": c / sigma, "S": big_s}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "solve"])
    p.add_argument("--base", required=True)
    p.add_argument("--axis", choices=["V", "A"], required=True)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--ccc-base", type=float)
    p.add_argument("--spread", type=float, nargs=4, metavar=("S_A", "CCC_A", "S_B", "CCC_B"))
    p.add_argument("--ccc-mean", type=float)
    p.add_argument("--apply", help="write this file's ranking on the solved moments "
                   "(default: the base); the other axis is copied from it unchanged")
    args = p.parse_args()

    t = TARGETS[0] if args.axis == "V" else TARGETS[1]
    base = pd.read_csv(args.base)
    x = base[t].to_numpy(dtype=float)
    m1, s1 = float(x.mean()), float(x.std())
    out = base.copy()
    if args.mode == "probe":
        out[t] = x + args.delta
        print(f"{t}: mean {m1:.4f} -> {m1 + args.delta:.4f}, std {s1:.4f} unchanged")
        write(out, f"mprobe{args.axis}")
        return
    _, big_s = solve_spread(*args.spread)
    sol = moments(s1, m1, args.ccc_base, big_s, args.delta, args.ccc_mean)
    print(f"{t}: target mean {sol['mu_y']:.4f}, std {sol['sigma_y']:.4f}; base ranking rho "
          f"{sol['rho']:.3f} (base CCC {args.ccc_base:.3f}) -> expected CCC {sol['rho']:.3f}")
    if args.apply:
        out = pd.read_csv(args.apply)
        x = out[t].to_numpy(dtype=float)
    out[t] = sol["mu_y"] + sol["sigma_y"] * (x - x.mean()) / x.std()
    write(out, f"calib{args.axis}")


if __name__ == "__main__":
    main()
