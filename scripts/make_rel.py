# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reliability-weighted rescaling across languages (docs/MLAR.md, section 7).

    make rel      # needs `make submissions3` and `make mlar0`; ~1 min

The CCC is computed on the pooled test set, so the spread given to each language matters.
For a score p_g whose correlation with the target inside group g is r_g, the best pooled
prediction is mu_g + r_g * sigma_y * z_g: the noisier a group, the smaller its spread.
textlex does the opposite: one Ridge per language gives French a spread 2 to 2.5 times the
English one, although French scores (very short speeches) are the least reliable. Per
language, this script

1. clips the score at median +/- 4 robust standard deviations (1.4826 * MAD): in textlex
   arousal, 2 % of the rows (procedural one-liners) carry 49 % of the variance;
2. sets its standard deviation proportional to a label-free reliability: the textlex
   loading on the MLAR-0 cross-family factor (reports/mlar0_diagnostics.md). Arousal has no
   identifiable English factor, so both languages get the same spread (neutral choice);
3. keeps the language means, then applies the usual global calibration (mean and std of
   the reference submission), so the leaderboard CCC differs only through the ranking.

The leaderboard scores the two axes separately. The candidate therefore tests one idea per
axis against textlex (V 0.30, A 0.16): valence = textlex rescaled; arousal = MLAR-0 (French
GloVe arousal axis) as is. Prints aggregates only, never text.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from hparis import config
from hparis.data import load
from hparis.evaluate import calibrate

ID, TARGETS = config.ID_COL, config.TARGETS
V, A = TARGETS

# textlex loading on the MLAR-0 factor, per language (reports/mlar0_diagnostics.md, 28/11).
LOADINGS = {V: {"en": 0.95, "fr": 0.71}, A: {"en": 1.0, "fr": 1.0}}


def robust_clip(p: np.ndarray, k: float) -> np.ndarray:
    med = np.median(p)
    mad = 1.4826 * np.median(np.abs(p - med))
    return np.clip(p, med - k * mad, med + k * mad)


def rescale(p: np.ndarray, lang: np.ndarray, loadings: dict[str, float], k: float) -> np.ndarray:
    """Per language: robust clip, then std proportional to the loading, language mean kept."""
    out = np.empty_like(p, dtype=float)
    for g, lam in loadings.items():
        m = lang == g
        q = robust_clip(p[m], k)
        out[m] = q.mean() + lam * (q - q.mean()) / q.std()
    return out


def describe(name: str, p: np.ndarray, source: np.ndarray) -> None:
    by = pd.Series(p).groupby(source).std().round(3).to_dict()
    z = (p - p.mean()) / p.std()
    tail = (z[np.abs(z) > 4] ** 2).sum() / (z ** 2).sum()
    print(f"  {name:<10} std by parliament {by} | variance share |z|>4: {tail:.1%}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--textlex", required=True, help="submissions/textlex_*.csv")
    p.add_argument("--mlar0", required=True, help="submissions/mlar0_*.csv")
    p.add_argument("--k", type=float, default=4.0, help="robust clip, in robust std")
    args = p.parse_args()

    meta = load(config.TEST_PREP, columns=[ID, "source", "lang"])
    tl, ml = pd.read_csv(args.textlex), pd.read_csv(args.mlar0)
    for d in (tl, ml):
        assert (d[ID].to_numpy() == meta[ID].to_numpy()).all(), "ids differ from the test set"
    lang, source = meta["lang"].to_numpy(), meta["source"].to_numpy()

    val = rescale(tl[V].to_numpy(), lang, LOADINGS[V], args.k)
    out = pd.DataFrame({
        V: calibrate(val, tl[V].mean(), tl[V].std(ddof=0)),
        A: ml[A].to_numpy(),
    })

    for t in TARGETS:
        print(t)
        describe("textlex", tl[t].to_numpy(), source)
        describe("candidate", out[t].to_numpy(), source)
        print(f"  corr(candidate, textlex) = {np.corrcoef(out[t], tl[t])[0, 1]:.3f}")

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    sub = out.copy()
    sub.insert(0, ID, meta[ID].to_numpy())
    assert (sub[ID].to_numpy() == template[ID].to_numpy()).all(), "ids differ from template"
    assert sub[TARGETS].notna().all().all(), "missing predictions"
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = config.SUBMISSIONS_DIR / f"rel_{stamp}.csv"
    sub.to_csv(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)} ({len(sub):,} rows)")


if __name__ == "__main__":
    main()
