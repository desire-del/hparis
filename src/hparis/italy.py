# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Italian evaluation and bridge routing for `x_Italia.csv` (Task 2 comparison).

`x_Italia.csv` (~438k speeches) has no `id` or `source` column, so `_language(df)` routes
it to `"other"`. Enabling `EnsembleScorer.bridge_other = True` applies `FrenchBridge` to
shared columns (`docs/ITALY_BRIDGE.md` N5: 103/103 cols, IT 12/12, reaction AUC 0.589 -> 0.664).

    python -m hparis.italy --model models/ensemble_v6.joblib --nrows 30000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from hparis import config
from hparis.columns import REACTION_COLS
from hparis.ensemble import ENSEMBLE_FILE, EnsembleScorer
from hparis.validity_checks import CONVERGENT, LENGTH_COL, run_checks

ITALY_FILE = config.DATA_RAW / "x_Italia.csv"
SAMPLE_FILE = config.DATA_RAW / "sample_x_test.csv"


def available_columns(model: EnsembleScorer, header_cols: list[str]) -> tuple[list[str], list[str]]:
    """Return `(missing_bridge_cols, available_usecols)` against a CSV header."""
    header_set = set(header_cols)
    bridge = getattr(model, "bridge", None)
    bridge_cols = getattr(bridge, "all_feature_cols", getattr(bridge, "feature_cols", [])) if bridge else []
    missing = [c for c in bridge_cols if c not in header_set]
    extra = ["date", LENGTH_COL, *REACTION_COLS, *(c for _, c, _ in CONVERGENT)]
    req = list(dict.fromkeys([*model.required_columns(), *extra]))
    return missing, [c for c in req if c in header_set]


def sample_italy(
    path: Path = ITALY_FILE,
    n_rows: int = 30_000,
    usecols: list[str] | None = None,
    chunksize: int = 50_000,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Chunked uniform sample of up to `n_rows` Italian speeches using `usecols`."""
    rng = np.random.default_rng(seed)
    frac = min(1.0, max(0.08, n_rows / 400_000))
    parts = [
        chunk.sample(frac=frac, random_state=int(rng.integers(1 << 31)))
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize)
    ]
    df = pd.concat(parts, ignore_index=True)
    if len(df) > n_rows:
        df = df.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    return df


def predict_italy(model: EnsembleScorer, df: pd.DataFrame, use_bridge: bool = True) -> pd.DataFrame:
    """Predict `[0, 1]` valence/arousal scores, optionally routing `"other"` through the bridge."""
    prev = getattr(model, "bridge_other", False)
    model.bridge_other = use_bridge
    try:
        return model.predict(df)
    finally:
        # Restore caller's flag so the loaded EnsembleScorer is not mutated.
        model.bridge_other = prev


def agreement_summary(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Correlation, MAE and mean/std comparison between NRC-only and bridged scores."""
    rows = []
    for t in config.TARGETS:
        b, a = before[t].to_numpy(dtype=float), after[t].to_numpy(dtype=float)
        rows.append({
            "target": t,
            "pearson": float(pearsonr(b, a).statistic),
            "spearman": float(spearmanr(b, a).statistic),
            "mae": float(np.mean(np.abs(b - a))),
            "mean_before": float(np.mean(b)),
            "std_before": float(np.std(b)),
            "mean_after": float(np.mean(a)),
            "std_after": float(np.std(a)),
        })
    return pd.DataFrame(rows)


def length_adjusted_means(
    df: pd.DataFrame,
    scores: pd.DataFrame,
    group_col: str = "source",
    length_col: str = LENGTH_COL,
) -> dict[str, pd.DataFrame]:
    """Raw and `log_n_words`-adjusted group means via centered OLS residualisation."""
    x = df[length_col].to_numpy(dtype=float)
    x_c = x - np.mean(x)
    var_x = float(np.var(x_c))
    out: dict[str, pd.DataFrame] = {}
    for t in config.TARGETS:
        y = scores[t].to_numpy(dtype=float)
        slope = float(np.mean(x_c * (y - np.mean(y))) / var_x) if var_x > 0.0 else 0.0
        adj = y - slope * x_c
        tmp = pd.DataFrame({group_col: df[group_col].to_numpy(), "raw": y, "adj": adj})
        out[t] = tmp.groupby(group_col)[["raw", "adj"]].mean()
    return out


def evaluate_italy(
    model_path: Path = ENSEMBLE_FILE,
    italy_path: Path = ITALY_FILE,
    sample_path: Path = SAMPLE_FILE,
    n_rows: int = 30_000,
) -> None:
    """Run before/after validity, agreement, year distribution and international comparison."""
    model = EnsembleScorer.load(model_path)
    header = list(pd.read_csv(italy_path, nrows=0).columns)
    missing, usecols = available_columns(model, header)
    print(f"Missing bridge columns in {italy_path.name}: {missing}")
    if missing:
        raise ValueError(f"Cannot apply bridge to Italy: missing {missing}")

    df_it = sample_italy(italy_path, n_rows=n_rows, usecols=usecols)
    before = predict_italy(model, df_it, use_bridge=False)
    after = predict_italy(model, df_it, use_bridge=True)

    for label, sc in (("BEFORE (NRC only)", before), ("AFTER (Bridge)", after)):
        chk = run_checks(df_it, sc)
        print(f"\n=== VALIDITY {label} ===")
        print(chk.round(4).to_string(index=False))
        print(f"Passed: {int(chk.ok.fillna(False).sum())}/{int(chk.ok.notna().sum())}")

    print("\n=== AGREEMENT BEFORE vs AFTER ===")
    print(agreement_summary(before, after).round(4).to_string(index=False))

    if "date" in df_it.columns:
        years = pd.to_datetime(df_it["date"], errors="coerce").dt.year
        yr_df = pd.DataFrame({
            "decade": (years // 10) * 10,
            "v_before": before[config.TARGETS[0]], "v_after": after[config.TARGETS[0]],
            "a_before": before[config.TARGETS[1]], "a_after": after[config.TARGETS[1]],
        }).dropna(subset=["decade"])
        print("\n=== DISTRIBUTION BY DECADE ===")
        print(yr_df.groupby("decade").agg(["count", "mean", "std"]).round(4).to_string())

    if sample_path.exists() and LENGTH_COL in df_it.columns:
        s_header = list(pd.read_csv(sample_path, nrows=0).columns)
        s_cols = list(dict.fromkeys(c for c in [*model.required_columns(), LENGTH_COL] if c in s_header))
        df_intl = pd.read_csv(sample_path, usecols=s_cols)
        sc_intl = model.predict(df_intl)
        it_meta = df_it[[LENGTH_COL]].assign(source="italia")
        df_all = pd.concat([df_intl[["source", LENGTH_COL]], it_meta], ignore_index=True)
        for label, sc_it in (("BEFORE", before), ("AFTER", after)):
            sc_all = pd.concat([sc_intl, sc_it], ignore_index=True)
            print(f"\n=== INTERNATIONAL COMPARISON ({label}) ===")
            for t, tbl in length_adjusted_means(df_all, sc_all).items():
                print(f"-- {t} --\n{tbl.round(4).to_string()}")


def main() -> None:
    """CLI entrypoint for Italian bridge evaluation."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, default=ENSEMBLE_FILE)
    p.add_argument("--italy", type=Path, default=ITALY_FILE)
    p.add_argument("--sample", type=Path, default=SAMPLE_FILE)
    p.add_argument("--nrows", type=int, default=30_000)
    args = p.parse_args()
    evaluate_italy(args.model, args.italy, args.sample, args.nrows)


if __name__ == "__main__":
    main()
