# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Train and evaluate the Europarl French silver-label model (N13)."""
from __future__ import annotations

import argparse
import time

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from hparis import config
from hparis.columns import REACTION_COLS
from hparis.ensemble import EnsembleScorer
from hparis.ensemble_text import FRENCH
from hparis.europarl import (
    EUROPARL_MODEL_FILE,
    EUROPARL_SAMPLE_FILE,
    EuroparlFrScorer,
    load_europarl_sample,
    score_english_sentences,
)
from hparis.validity_checks import CONVERGENT, LENGTH_COL, run_checks

SAMPLE_TEST_FILE = config.DATA_RAW / "sample_x_test.csv"
V6_MODEL_FILE = config.MODELS_DIR / "ensemble_v6.joblib"


def _fr_usecols(ens: EnsembleScorer) -> list[str]:
    """Minimal columns needed to score and validate French speeches."""
    extra = ["date", LENGTH_COL, *REACTION_COLS, *(c for _, c, _ in CONVERGENT)]
    header = set(pd.read_csv(SAMPLE_TEST_FILE, nrows=0).columns)
    return [c for c in dict.fromkeys([*ens.required_columns(), *extra]) if c in header]


def main() -> None:
    """Run Europarl projection, grouped CV training, and French validity evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nrows", type=int, default=60_000)
    p.add_argument("--save", action="store_true", help="Save fitted model to models/europarl_fr.joblib")
    args = p.parse_args()

    t0 = time.perf_counter()
    ens = EnsembleScorer.load(V6_MODEL_FILE)
    ep = load_europarl_sample(EUROPARL_SAMPLE_FILE, nrows=args.nrows)
    print(f"Loaded {len(ep)} Europarl pairs in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    silver = score_english_sentences(ens, ep["en"])
    print(f"Scored EN silver labels in {time.perf_counter() - t1:.1f}s")
    for t in config.TARGETS:
        print(f"  silver {t}: mean={silver[t].mean():.4f}, std={silver[t].std():.4f}")

    t2 = time.perf_counter()
    scorer = EuroparlFrScorer().fit(ep["fr"], silver, groups=ep["block_id"])
    print(f"Trained EuroparlFrScorer (alpha={scorer.alpha}) in {time.perf_counter() - t2:.1f}s")
    print("  OOF fidelity:", {k: round(v, 4) for k, v in scorer.cv_fidelity.items()})

    df_all = pd.read_csv(SAMPLE_TEST_FILE, usecols=_fr_usecols(ens))
    df_fr = df_all[df_all["source"].isin(FRENCH)].reset_index(drop=True)
    print(f"Evaluating on {len(df_fr)} French speeches from sample_x_test.csv")

    bridge_scores = ens.predict(df_fr)
    t3 = time.perf_counter()
    ep_scores = scorer.predict(df_fr)
    dt_fr = time.perf_counter() - t3
    print(f"Inference time (EuroparlFrScorer on {len(df_fr)} FR): {dt_fr:.2f}s ({dt_fr / len(df_fr) * 10000:.1f}s / 10k)")

    for t in config.TARGETS:
        r = float(pearsonr(bridge_scores[t], ep_scores[t]).statistic)
        rho = float(spearmanr(bridge_scores[t], ep_scores[t]).statistic)
        print(f"  Agreement vs v6 bridge ({t}): Pearson={r:.4f}, Spearman={rho:.4f}")

    checks = run_checks(df_fr, ep_scores)
    n_ok = int(checks["ok"].fillna(False).sum())
    n_tot = int(checks["ok"].notna().sum())
    print(f"Validity FR (EuroparlFrScorer): {n_ok}/{n_tot} checks passed")
    print(checks.round(4).to_string(index=False))

    checks_bridge = run_checks(df_fr, bridge_scores)
    b_ok = int(checks_bridge["ok"].fillna(False).sum())
    b_tot = int(checks_bridge["ok"].notna().sum())
    print(f"Validity FR (v6 bridge baseline): {b_ok}/{b_tot} checks passed")

    if args.save:
        scorer.save(EUROPARL_MODEL_FILE)
        print(f"Saved {EUROPARL_MODEL_FILE}")


if __name__ == "__main__":
    main()
