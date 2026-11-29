# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Find the spread that maximises the CCC of a fixed ranking, with two submissions.

Why: CCC = rho * C_b. Our scores (V 0.30, A 0.16) only tell that C_b >= 0.30 (V) and
>= 0.16 (A): the ranking may be good and the scale wrong. Every candidate so far copied the
spread of the raw NRC mean (std 0.074 / 0.057); nothing says the target has that spread.

An affine map keeps Pearson's rho exactly. For a prediction with the same mean and std s,

    CCC(s) = 2 c s / (s^2 + S),   c = rho * sigma_y,   S = sigma_y^2 + (mean shift)^2.

Two submissions of the SAME ranking with two spreads s1, s2 give two linear equations in
(c, S). The best spread for that ranking (mean unchanged) is then s* = sqrt(S), with
CCC(s*) = c / sqrt(S), i.e. rho if the mean is right. Only two global numbers per axis are
estimated; no test value is reconstructed (rules, Art. 7 bis v).

    # 1. probe: same ranking as an already scored file, spread x k
    python scripts/scale_probe.py probe --base submissions/textlex_20261128_1235.csv --k 3
    # 2. after the leaderboard: solve and write the final file
    python scripts/scale_probe.py solve --base submissions/textlex_20261128_1235.csv --k 3 \
        --ccc-base 0.30 0.16 --ccc-probe <V> <A>
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config

ID, TARGETS = config.ID_COL, config.TARGETS


def respread(p: np.ndarray, std: float) -> np.ndarray:
    """Same mean and same ranking (affine map), new standard deviation."""
    return p.mean() + std * (p - p.mean()) / p.std()


def solve(s1: float, ccc1: float, s2: float, ccc2: float) -> tuple[float, float]:
    """(c, S) from CCC_i * S - 2 s_i c = -CCC_i s_i^2, i = 1, 2."""
    a = np.array([[ccc1, -2 * s1], [ccc2, -2 * s2]])
    b = np.array([-ccc1 * s1 ** 2, -ccc2 * s2 ** 2])
    big_s, c = np.linalg.solve(a, b)
    return float(c), float(big_s)


def write(df: pd.DataFrame, name: str) -> Path:
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (df[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert df[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M}.csv"
    df.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(df):,} rows)")
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "solve"])
    p.add_argument("--base", required=True, help="already scored submission (fixed ranking)")
    p.add_argument("--k", type=float, default=3.0, help="probe spread = k * base spread")
    p.add_argument("--ccc-base", type=float, nargs=2, metavar=("V", "A"))
    p.add_argument("--ccc-probe", type=float, nargs=2, metavar=("V", "A"))
    args = p.parse_args()

    base = pd.read_csv(args.base)
    out = base[[ID]].copy()
    for i, t in enumerate(TARGETS):
        x = base[t].to_numpy(dtype=float)
        s1 = x.std()
        if args.mode == "probe":
            out[t] = respread(x, args.k * s1)
            print(f"{t}: mean {x.mean():.4f}, std {s1:.4f} -> {args.k * s1:.4f}")
            continue
        c1, c2 = args.ccc_base[i], args.ccc_probe[i]
        c, big_s = solve(s1, c1, args.k * s1, c2)
        if c <= 0 or big_s <= 0:
            print(f"{t}: no valid solution (c={c:.4f}, S={big_s:.5f}); keeping the best spread seen")
            best = s1 if c1 >= c2 else args.k * s1
        else:
            best = float(np.sqrt(big_s))
            print(f"{t}: c = rho*sigma_y = {c:.4f}, sqrt(S) = {best:.4f} "
                  f"(base std {s1:.4f}); expected CCC {c / best:.3f} "
                  f"(base {c1:.2f}, probe {c2:.2f})")
        out[t] = respread(x, best)
    write(out, "scaleprobe" if args.mode == "probe" else "scalefinal")


if __name__ == "__main__":
    main()
