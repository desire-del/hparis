# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Run v6 robustness, fairness, stability, and cross-parliament transfer analyses."""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hparis import config
from hparis import validity_checks as validity
from hparis.columns import REACTION_COLS
from hparis.ensemble import EnsembleScorer
from hparis.meta_fit import build_human_oof_dataset
from hparis.robustness import (
    _bridge_kwargs_from,
    add_analysis_groups,
    bridge_seed_stability,
    compute_teacher_scores,
    cross_parliament_transfer,
    evaluate_subgroups,
    meta_bootstrap_stability,
)

VAL, ARO = config.TARGETS
EN_SOURCES = ("uk_commons", "us_congress")
FR_SOURCES = ("senat", "assemblee")
FIG_DIR = config.ROOT / "reports" / "figures"
OUT_DIR = config.ROOT / "reports"


def _needed_columns(model: EnsembleScorer) -> list[str]:
    conv_cols = [c for _, c, _ in validity.CONVERGENT]
    extra = [*REACTION_COLS, *conv_cols, validity.LENGTH_COL, "date", "source", "id"]
    return list(dict.fromkeys([*model.required_columns(), *extra]))


def _sample_en_train(cols: list[str], per_source: int = 10_000) -> pd.DataFrame:
    """Sample up to `per_source` UK and US speeches from train in memory-bounded chunks."""
    path = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    if not path.exists():
        df = pd.read_csv(config.DATA_RAW / "sample_x_test.csv", usecols=lambda c: c in set(cols))
        return df[df["source"].isin(EN_SOURCES)].reset_index(drop=True)
    col_set = set(cols)
    rng = np.random.default_rng(config.SEED)
    kept: dict[str, list[pd.DataFrame]] = {s: [] for s in EN_SOURCES}
    counts = {s: 0 for s in EN_SOURCES}
    for chunk in pd.read_csv(path, usecols=lambda c: c in col_set, chunksize=50_000):
        for s in EN_SOURCES:
            if counts[s] >= per_source:
                continue
            sub = chunk[chunk["source"] == s]
            if len(sub) == 0:
                continue
            take = sub.sample(frac=0.15, random_state=int(rng.integers(1 << 31)))
            if len(take) == 0:
                take = sub.head(min(len(sub), per_source - counts[s]))
            kept[s].append(take)
            counts[s] += len(take)
        if all(counts[s] >= per_source for s in EN_SOURCES):
            break
    parts = [pd.concat(kept[s], ignore_index=True).head(per_source) for s in EN_SOURCES if kept[s]]
    return pd.concat(parts, ignore_index=True)


def _plot_subgroups(sub_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=False)
    titles = {"source": "Parlement", "decade": "Décennie", "length_bin": "Longueur (mots)"}
    order_map = {
        "source": ["uk_commons", "us_congress", "senat", "assemblee"],
        "decade": ["1980s", "1990s", "2000s", "2010s", "2020s"],
        "length_bin": ["<=10", "11-30", "31-100", ">100"],
    }
    for ax, col in zip(axes, ("source", "decade", "length_bin")):
        d = sub_df[sub_df["group_by"] == col].copy()
        d["order"] = d["group"].map({k: i for i, k in enumerate(order_map[col])}).fillna(99)
        d = d.sort_values("order")
        x = np.arange(len(d))
        ax.errorbar(x - 0.12, d["v_mean"], yerr=[d["v_mean"] - d["v_ci_lo"], d["v_ci_hi"] - d["v_mean"]],
                    fmt="o", capsize=4, label="Valence", color="#1f77b4")
        ax.errorbar(x + 0.12, d["a_mean"], yerr=[d["a_mean"] - d["a_ci_lo"], d["a_ci_hi"] - d["a_mean"]],
                    fmt="s", capsize=4, label="Arousal", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(d["group"], rotation=25, ha="right", fontsize=9)
        ax.set_title(titles[col])
        ax.set_ylim(0.38, 0.62)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score moyen (IC 95 % bootstrap)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Équité et distribution des prédictions v6 par sous-groupe (n = 10 000)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_validity(sub_df: pd.DataFrame, out_path: Path) -> None:
    d = sub_df.copy()
    labels = [f"{r['group_by']}: {r['group']}" for _, r in d.iterrows()]
    y = np.arange(len(d))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    c1 = ["#2ca02c" if (pd.notna(v) and v > 0.5) else "#d62728" for v in d["auc_reaction"]]
    ax1.barh(y, d["auc_reaction"].fillna(0.5), color=c1, alpha=0.85)
    ax1.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Seuil aléatoire (0,5)")
    ax1.set_xlim(0.35, 0.72)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_title("AUC réactions (arousal)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="x", alpha=0.3)

    rho_abs = d["rho_a_len"].abs().fillna(0.0)
    c2 = ["#2ca02c" if v < 0.3 else "#d62728" for v in rho_abs]
    ax2.barh(y, rho_abs, color=c2, alpha=0.85)
    ax2.axvline(0.3, color="black", linestyle="--", linewidth=1, label="Seuil |rho| < 0,30")
    ax2.set_xlim(0.0, 0.5)
    ax2.set_title("|Spearman(arousal, longueur)|")
    ax2.legend(fontsize=8)
    ax2.grid(axis="x", alpha=0.3)
    fig.suptitle("Validité sans étiquette par sous-groupe (modèle v6)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_transfer_and_stability(xfer_df: pd.DataFrame, meta_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    regimes = ["uk_only", "us_only", "joint"]
    x = np.arange(len(regimes))
    width = 0.2
    combos = [("uk_commons", VAL, "UK eval - V"), ("us_congress", VAL, "US eval - V"),
              ("uk_commons", ARO, "UK eval - A"), ("us_congress", ARO, "US eval - A")]
    for i, (ep, tgt, lbl) in enumerate(combos):
        vals = [xfer_df[(xfer_df["train_regime"] == r) & (xfer_df["eval_parliament"] == ep)
                        & (xfer_df["target"] == tgt)]["pearson_r"].iloc[0] for r in regimes]
        ax1.bar(x + (i - 1.5) * width, vals, width=width, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["UK seul", "US seul", "Commun (UK+US)"])
    ax1.set_ylim(0.5, 1.0)
    ax1.set_ylabel("Fidélité (r de Pearson vs professeur EN)")
    ax1.set_title("Transfert du pont entre parlements anglais")
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    en_meta = meta_df[meta_df["lang"] == "en"].copy()
    en_meta["lbl"] = [f"{'V' if t == VAL else 'A'}:{c}" for t, c in zip(en_meta["target"], en_meta["component"])]
    ym = np.arange(len(en_meta))
    ax2.barh(ym, en_meta["mean"], xerr=en_meta["std"], capsize=3, color="#4c72b0", alpha=0.85)
    ax2.set_yticks(ym)
    ax2.set_yticklabels(en_meta["lbl"], fontsize=8.5)
    ax2.set_xlabel("Poids moyen +/- écart-type (3 bootstraps)")
    ax2.set_title("Stabilité bootstrap du méta-modèle EN")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Execute all v6 robustness checks and write summaries + figures."""
    t0 = time.perf_counter()
    if not FIG_DIR.exists():
        FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = EnsembleScorer.load(config.MODELS_DIR / "ensemble_v6.joblib")
    cols = _needed_columns(model)

    sample_df = pd.read_csv(config.DATA_RAW / "sample_x_test.csv", usecols=lambda c: c in set(cols))
    sample_df = add_analysis_groups(sample_df)
    scores = model.predict(sample_df)
    sub_tables = [evaluate_subgroups(sample_df, scores, g) for g in ("source", "decade", "length_bin")]
    sub_df = pd.concat(sub_tables, ignore_index=True)
    sub_df.to_csv(OUT_DIR / "robust_subgroups_v6.csv", index=False)
    print("=== SUBGROUPS ===\n", sub_df.round(4).to_string(index=False))

    df_en = _sample_en_train(cols, per_source=10_000)
    df_fr = sample_df[sample_df["source"].isin(FR_SOURCES)].reset_index(drop=True)
    teacher = compute_teacher_scores(model, df_en)
    b_kw = _bridge_kwargs_from(model.bridge)

    fid_df, pair_df = bridge_seed_stability(df_en, teacher, df_fr, seeds=(42, 123, 999), bridge_kwargs=b_kw)
    fid_df.to_csv(OUT_DIR / "robust_bridge_fidelity_v6.csv", index=False)
    pair_df.to_csv(OUT_DIR / "robust_bridge_seeds_v6.csv", index=False)
    print("\n=== BRIDGE SEEDS ===\n", pair_df.round(5).to_string(index=False))

    xfer_df, xfer_fr_df = cross_parliament_transfer(df_en, teacher, df_fr, bridge_kwargs=b_kw)
    xfer_df.to_csv(OUT_DIR / "robust_cross_parliament_v6.csv", index=False)
    xfer_fr_df.to_csv(OUT_DIR / "robust_cross_parliament_fr_v6.csv", index=False)
    print("\n=== CROSS-PARLIAMENT TRANSFER ===\n", xfer_df.round(4).to_string(index=False))
    print("\n=== CROSS-PARLIAMENT FR AGREEMENT ===\n", xfer_fr_df.round(4).to_string(index=False))

    bundle = build_human_oof_dataset()
    meta_df = meta_bootstrap_stability(bundle, seeds=(42, 123, 999))
    meta_df.to_csv(OUT_DIR / "robust_meta_bootstrap_v6.csv", index=False)
    print("\n=== META BOOTSTRAP ===\n", meta_df.round(4).to_string(index=False))

    _plot_subgroups(sub_df, FIG_DIR / "robust_subgroups_v6.png")
    _plot_validity(sub_df, FIG_DIR / "robust_validity_v6.png")
    _plot_transfer_and_stability(xfer_df, meta_df, FIG_DIR / "robust_transfer_stability_v6.png")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
