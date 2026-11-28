# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Put one candidate, or the best blend of several, on the estimated target scale.

    # one candidate
    python scripts/recalibrate.py --files submissions/a.csv --mean 0.491 0.459 --std 0.083 0.057
    # best blend: rho of each file per axis (leaderboard CCC on the target scale)
    python scripts/recalibrate.py --files a.csv b.csv --rho-v 0.43 0.47 --rho-a 0.34 0.20 \
        --mean 0.491 0.459 --std 0.083 0.057

Weights and expected correlation come from `hparis.affect.blend` (docs/AFFECT_TRANSFER.md).
"""
from __future__ import annotations

import argparse
from datetime import datetime

import pandas as pd

from hparis import config
from hparis.affect import blend, to_scale

ID, TARGETS = config.ID_COL, config.TARGETS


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
    out = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    for s in subs:
        assert (s[ID].to_numpy() == out[ID].to_numpy()).all(), "ids differ from template"
    for j, (t, rho) in enumerate(zip(TARGETS, (args.rho_v, args.rho_a), strict=True)):
        z, info = blend([s[t].to_numpy(dtype=float) for s in subs], rho)
        out[t] = to_scale(z, args.mean[j], args.std[j])
        print(f"{t[:7]}: mean {args.mean[j]}, std {args.std[j]} {info or ''}")
    assert out[TARGETS].notna().all().all(), "missing predictions"
    path = config.SUBMISSIONS_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M}.csv"
    out.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
