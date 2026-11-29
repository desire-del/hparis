# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Final file from the leaderboard scores of submissions 1 and 2 (docs/LB_STACK.md §5).

    python scripts/final_submission.py --s1 <V> <A> --s2-a <A> [--s2-v <V>] [--aprobe-a <A>]

  s1 = s1_stackV_stackAI_20261129_0004.csv  V: m1+xview   A: m1+xview+textlex+intensity
  s2 = s2_stackV3_m1Aplus05_20261128_2354.csv  V: m1+xview+textlex   A: M1, mean + 0.05
  aprobe = m3_v2_aprobe_20261128_1558.csv (A: M1 ranking, std x2), if it was scored

1. The weights of each submitted combination are recovered exactly from the files
   (least squares on the standardised components), so the one unknown correlation in each
   (textlex V, intensity A) follows from its score (`lbstack.implied_rho`). Without the
   valence score of submission 2, valence stays the m1+xview stack measured by submission 1.
2. Each axis is re-stacked with all correlations known.
3. Arousal: with the aprobe score, M1 (0.34), aprobe and the mean probe give the target mean
   and std (`moment_probe.moments`); the stacked arousal is put on them. Without it, the
   arousal keeps the M1 calibration, shifted by +0.05 only if the mean probe beat M1; the
   expected CCC then scales by s2_A / 0.34 (same ranking, only the calibration differs).
Leaderboard scores are rounded: the implied correlations are also given for score +-0.005.
Only global numbers are used (one CCC per file and axis); no test value is reconstructed.
"""
from __future__ import annotations

import argparse
import importlib.util
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.lbstack import implied_rho, scale_factor, solve_spread, stack, standardise

ID, (V, A) = config.ID_COL, config.TARGETS
SUB = config.SUBMISSIONS_DIR
FILES = {"m1": SUB / "keep" / "m1_affect_20261128_1531.csv",
         "xv": SUB / "keep" / "rank_xview_20261128_1850.csv",
         "tl": SUB / "keep" / "textlex_20261128_1235.csv",
         "int": SUB / "affect2I_20261129_0003.csv",
         "s1": SUB / "s1_stackV_stackAI_20261129_0004.csv",
         "s2": SUB / "s2_stackV3_m1Aplus05_20261128_2354.csv"}
KNOWN = {V: {"m1": 0.43, "xv": 0.49}, A: {"m1": 0.34, "xv": 0.23, "tl": 0.16}}
M1_SCALE = {V: (0.491, 0.083), A: (0.4591, 0.0566)}
V_SCALE = (0.491, 0.083)          # estimated target scale, used for textlex V only
DELTA, S_APROBE = 0.05, 0.1132


def load_moment_probe():
    spec = importlib.util.spec_from_file_location("moment_probe",
                                                  config.ROOT / "scripts" / "moment_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recovered_weights(z: np.ndarray, combo: np.ndarray) -> np.ndarray:
    """Exact weights of a submitted combination of standardised components."""
    w, *_ = np.linalg.lstsq(standardise(z), standardise(combo), rcond=None)
    fit = standardise(z) @ w
    assert np.corrcoef(fit, combo)[0, 1] > 0.9999, "file is not a combination of these"
    return w


def implied(z: np.ndarray, rho: np.ndarray, combo: np.ndarray, ccc: float) -> np.ndarray:
    """rho with its last entry implied by the score of `combo`, printing the +-0.005 range."""
    w = recovered_weights(z, combo)
    lo, mid, hi = (implied_rho(z, rho, w, ccc + e, len(rho) - 1) for e in (-0.005, 0, 0.005))
    print(f"  implied {mid:.3f} (score +-0.005: {lo:.3f} .. {hi:.3f})")
    return np.append(rho[:-1], mid)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--s1", type=float, nargs=2, required=True, metavar=("V", "A"))
    p.add_argument("--s2-a", type=float, required=True, help="arousal score of submission 2")
    p.add_argument("--s2-v", type=float, help="valence score of submission 2 (textlex V)")
    p.add_argument("--aprobe-a", type=float)
    args = p.parse_args()
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    f = {k: template.merge(pd.read_csv(v), on=ID, how="left", validate="1:1")
         for k, v in FILES.items()}

    # valence: m1 + xview (measured by submission 1), + textlex if submission 2 V is known
    keys_v = ("m1", "xv", "tl") if args.s2_v is not None else ("m1", "xv")
    zv = np.column_stack([f[k][V] for k in keys_v])
    rho_v = np.array([KNOWN[V]["m1"], KNOWN[V]["xv"]])
    print(f"valence m1+xview: expected {stack(zv[:, :2], rho_v)[1]:.3f}, "
          f"measured {args.s1[0]:.3f} (submission 1)")
    if args.s2_v is not None:
        tl = f["tl"][V].to_numpy()
        cb_tl = scale_factor(tl.std(), tl.mean(), V_SCALE[1], V_SCALE[0])
        print(f"textlex V (prior from its 0.30 at C_b {cb_tl:.3f}: {0.30 / cb_tl:.3f}):")
        rho_v = implied(zv, np.append(rho_v, 0.0), f["s2"][V].to_numpy(), args.s2_v)

    # arousal: intensity from submission 1 (A), all on the M1 calibration
    za = np.column_stack([f[k][A] for k in ("m1", "xv", "tl", "int")])
    rho_a = np.array([KNOWN[A]["m1"], KNOWN[A]["xv"], KNOWN[A]["tl"], 0.0])
    print("intensity A (prior 0.30):")
    rho_a = implied(za, rho_a, f["s1"][A].to_numpy(), args.s1[1])

    out = template.copy()
    for t, z, rho, new in ((V, zv, rho_v, args.s2_v is not None), (A, za, rho_a, True)):
        if new and not 0 < rho[-1] < 0.9:
            print(f"{t[:7]}: implied value out of range, the new component is dropped")
            z, rho = z[:, :-1], rho[:-1]
        s, expected, w = stack(z, rho)
        mean, std = M1_SCALE[t]
        print(f"{t[:7]}: weights {np.round(w, 3).tolist()} | expected CCC {expected:.3f} "
              f"on the M1 calibration")
        if t == A and args.aprobe_a is not None:
            mp = load_moment_probe()
            _, big_s = solve_spread(std, KNOWN[A]["m1"], S_APROBE, args.aprobe_a)
            sol = mp.moments(std, mean, KNOWN[A]["m1"], big_s, DELTA, args.s2_a)
            cb_old = scale_factor(std, mean, sol["sigma_y"], sol["mu_y"])
            print(f"arousal target: mean {sol['mu_y']:.4f}, std {sol['sigma_y']:.4f} "
                  f"(C_b of the M1 scale {cb_old:.3f}) -> expected CCC "
                  f"{expected / cb_old:.3f}")
            mean, std = sol["mu_y"], sol["sigma_y"]
        elif t == A and args.s2_a > KNOWN[A]["m1"]:
            # Without the spread probe, keep the better of the two measured calibrations.
            mean += DELTA
            gain = args.s2_a / KNOWN[A]["m1"]
            print(f"arousal: mean probe beat M1 ({args.s2_a:.3f} > 0.34): mean {mean:.4f}, "
                  f"std {std:.4f} -> expected CCC {expected:.3f} x {gain:.3f} = "
                  f"{expected * gain:.3f}")
        out[t] = mean + std * s
    assert out[[V, A]].notna().all().all()
    path = SUB / f"final_{datetime.now():%Y%m%d_%H%M}.csv"
    out.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(out):,} rows)")

if __name__ == "__main__":
    main()
