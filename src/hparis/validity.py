# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Label-free validity checks for valence / arousal scores.

Without ground truth, a score is judged on whether it behaves like the construct it claims
to measure (measurement-validity framework):
- convergent: it moves with independent signals of the same construct;
- external criterion: arousal is higher when the chamber reacts (applause, interruptions);
  these columns are excluded from model inputs (see `columns.py`), so the test is not circular;
- discriminant: valence and arousal are not redundant, and not just text length;
- fairness: score distribution per parliament.
Thresholds are indicative conventions, not official metrics: always read the values.

Caveat: a criterion stops being independent as soon as a model uses it as an input.

    python -m hparis.validity --method shrink --name sample_x_test
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from hparis import config
from hparis.columns import REACTION_COLS

VALENCE, AROUSAL = config.TARGETS

# (target, column, expected sign). The en_* columns come from fixed English word lists,
# built independently of the NRC lexicon.
CONVERGENT = [
    (VALENCE, "en_positive_frame_density", +1),
    (VALENCE, "en_thanks_density", +1),
    (VALENCE, "en_cooperation_density", +1),
    (VALENCE, "en_negative_frame_density", -1),
    (VALENCE, "en_confrontation_density", -1),
    (AROUSAL, "exclamation_density", +1),
    (AROUSAL, "en_emphasis_density", +1),
    (AROUSAL, "en_intensifier_density", +1),
]
LENGTH_COL = "log_n_words"
MAX_ABS_RHO_VA = 0.5      # valence and arousal should not be near-duplicates
MAX_ABS_RHO_LENGTH = 0.3  # a score should not be mostly a length proxy
MIN_POSITIVES_FOR_AUC = 20

CHECK_COLUMNS = ["check", "target", "detail", "value", "expected", "ok"]


def _rho(a, b) -> float:
    """Spearman correlation (nan-safe)."""
    return float(spearmanr(a, b, nan_policy="omit").statistic)


def convergent_checks(df: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """Spearman correlation with each independent signal, and whether its sign is as expected."""
    rows = []
    for target, col, sign in CONVERGENT:
        if col not in df.columns:
            continue
        rho = _rho(scores[target], df[col])
        rows.append({"check": "convergent", "target": target, "detail": col, "value": rho,
                     "expected": "> 0" if sign > 0 else "< 0", "ok": rho * sign > 0})
    return rows


def reaction_checks(df: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """AUC of arousal for speeches with any audience-reaction cue (expected > 0.5)."""
    cols = [c for c in REACTION_COLS if c in df.columns]
    if not cols:
        return []
    has_cue = (df[cols].to_numpy() > 0).any(axis=1)
    n_pos = int(has_cue.sum())
    if n_pos < MIN_POSITIVES_FOR_AUC or n_pos == len(df):
        return [{"check": "external_reaction", "target": AROUSAL,
                 "detail": f"only {n_pos} speeches with a cue", "value": np.nan,
                 "expected": "> 0.5", "ok": None}]
    auc = float(roc_auc_score(has_cue, scores[AROUSAL]))
    return [{"check": "external_reaction", "target": AROUSAL,
             "detail": f"AUC, {n_pos} speeches with a cue", "value": auc,
             "expected": "> 0.5", "ok": auc > 0.5}]


def discriminant_checks(df: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """Valence vs arousal, and each score vs text length."""
    rho_va = _rho(scores[VALENCE], scores[AROUSAL])
    rows = [{"check": "discriminant", "target": "both", "detail": "valence vs arousal",
             "value": rho_va, "expected": f"|rho| < {MAX_ABS_RHO_VA}",
             "ok": abs(rho_va) < MAX_ABS_RHO_VA}]
    if LENGTH_COL in df.columns:
        for target in config.TARGETS:
            rho = _rho(scores[target], df[LENGTH_COL])
            rows.append({"check": "discriminant", "target": target, "detail": "vs text length",
                         "value": rho, "expected": f"|rho| < {MAX_ABS_RHO_LENGTH}",
                         "ok": abs(rho) < MAX_ABS_RHO_LENGTH})
    return rows


def run_checks(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """All label-free checks as one tidy table."""
    rows = convergent_checks(df, scores) + reaction_checks(df, scores)
    rows += discriminant_checks(df, scores)
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


def per_source_summary(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of each score by parliament (fairness / comparability)."""
    if "source" not in df.columns:
        return pd.DataFrame()
    return scores.groupby(df["source"].to_numpy()).agg(["mean", "std"]).round(4)


def main() -> None:
    """Score a dataset with one method and print the validity report."""
    from hparis.data import load
    from hparis.unsup_fit import PARAMS_FILE
    from hparis.unsup_predict import build_model

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", default="shrink")
    p.add_argument("--name", default=config.TRAIN_FILE)
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--params", default=str(PARAMS_FILE))
    args = p.parse_args()

    df = load(args.name, nrows=args.nrows)
    scores = build_model(args.method, args.params).predict(df)
    checks = run_checks(df, scores)
    with pd.option_context("display.width", 140, "display.max_colwidth", 50):
        print(checks.round(4).to_string(index=False))
        print(per_source_summary(df, scores).to_string())
    print(f"{int(checks.ok.fillna(False).sum())}/{int(checks.ok.notna().sum())} checks passed")


if __name__ == "__main__":
    main()
