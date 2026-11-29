# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Optimal stack of already scored submissions, per axis (src/hparis/lbstack.py).

Each axis is handled independently: give the files and their leaderboard CCC for that
axis. Files must share the calibration on that axis (same mean and std), otherwise pass
--scale MEAN STD so that each CCC is converted to rho with its own C_b.

    python scripts/lb_stack.py \
        --v submissions/keep/m1_affect_20261128_1531.csv:0.43 \
            submissions/keep/rank_xview_20261128_1850.csv:0.49 \
        --a submissions/keep/m1_affect_20261128_1531.csv:0.34 \
            submissions/keep/rank_xview_20261128_1850.csv:0.23 \
            submissions/textlex_20261128_1235.csv:0.16 --name stack

The output is written on the components' common calibration (or --out-scale), so its
expected CCC is sqrt(CCC' R^-1 CCC), printed for each axis.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.lbstack import scale_factor, stack

ID, TARGETS = config.ID_COL, config.TARGETS


def parse(items: list[str]) -> list[tuple[str, float]]:
    out = []
    for it in items:
        path, ccc = it.rsplit(":", 1)
        out.append((path, float(ccc)))
    return out


def stack_axis(target: str, items: list[tuple[str, float]], template: pd.DataFrame,
               scale: tuple[float, float] | None,
               out_scale: tuple[float, float] | None) -> tuple[np.ndarray, str]:
    cols, rho, scales = [], [], []
    for path, ccc in items:
        df = template.merge(pd.read_csv(path, usecols=[ID, target]), on=ID, how="left",
                            validate="1:1")
        x = df[target].to_numpy(dtype=float)
        assert np.isfinite(x).all(), f"{path}: missing ids"
        m, s = float(x.mean()), float(x.std())
        cb = scale_factor(s, m, scale[1], scale[0]) if scale else 1.0
        cols.append(x)
        rho.append(ccc / cb)
        scales.append((round(m, 4), round(s, 4)))
    if not scale and len({sc for sc in scales}) > 1:
        raise SystemExit(f"{target}: calibrations differ {scales}; pass --scale MEAN STD")
    z = np.column_stack(cols)
    s, expected, w = stack(z, np.array(rho))
    mean, std = out_scale or (scale or scales[0])
    r = np.corrcoef(z, rowvar=False)[np.triu_indices(len(cols), 1)]
    unit = "rho (CCC = rho x C_b)" if scale else "CCC"
    info = (f"{target[:7]}: corr {np.round(r, 3).tolist()} | weights {np.round(w, 3).tolist()}"
            f" | expected {unit} {expected:.3f} (best single {max(rho):.3f}) | out "
            f"{mean:.4f} +- {std:.4f}")
    return mean + std * s, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v", nargs="+", required=True, metavar="FILE:CCC")
    p.add_argument("--a", nargs="+", required=True, metavar="FILE:CCC")
    p.add_argument("--scale-v", type=float, nargs=2, metavar=("MEAN", "STD"))
    p.add_argument("--scale-a", type=float, nargs=2, metavar=("MEAN", "STD"))
    p.add_argument("--out-v", type=float, nargs=2, metavar=("MEAN", "STD"))
    p.add_argument("--out-a", type=float, nargs=2, metavar=("MEAN", "STD"))
    p.add_argument("--name", default="stack")
    args = p.parse_args()

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    out = template.copy()
    for target, items, sc, osc in ((TARGETS[0], args.v, args.scale_v, args.out_v),
                                   (TARGETS[1], args.a, args.scale_a, args.out_a)):
        out[target], info = stack_axis(target, parse(items), template, sc, osc)
        print(info)
    assert out[TARGETS].notna().all().all()
    path = config.SUBMISSIONS_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M}.csv"
    out.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
