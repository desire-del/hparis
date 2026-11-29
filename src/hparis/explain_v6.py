# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Explainability analysis and jury-ready figures for the v6 ensemble model.

Extracts `MetaStack` weights, leave-one-out component ablations, `FrenchBridge` LightGBM
gain importances, and text-free aggregate CIs (`docs/EXPLAIN_V6.md` N10; zero raw text
output). Reads `models/ensemble_v6.joblib` and writes 4 PNGs under `reports/figures/`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble_text import _language, combine_scores
from hparis.meta import META_MODEL_FILE, MetaStack

VAL, ARO = config.TARGETS
AXIS_FR = {VAL: "Valence", ARO: "Éveil (Arousal)"}
LANG_FR = {"en": "Anglais", "fr": "Français"}
SOURCE_FR = {"uk_commons": "Communes (R.-U.)", "us_congress": "Congrès (É.-U.)",
             "assemblee": "Assemblée nat. (FR)", "senat": "Sénat (FR)"}
COMP_FR = {"nrc": "NRC", "emobank": "EmoBank", "warriner": "Warriner", "vader": "VADER", "transfer": "Transfert",
           "nrc_peak": "NRC (pic)", "lex_peak": "Lexique (pic)", "intensity": "Intensité",
           "bridge": "Pont FR", "fr_nrc": "NRC français"}
FAMILY_COLORS = {"nrc": "#2b6cb0", "en": "#2f855a", "ctx": "#d69e2e", "native": "#c53030", "autre": "#718096"}
LENGTH_BINS = [0, 14, 49, 149, 1_000_000]
LENGTH_LABELS = ["1-14 mots", "15-49 mots", "50-149 mots", "150+ mots"]


def feature_family(col: str) -> str:
    """Return the feature family (`nrc`, `en`, `ctx`, `native`, or `autre`) for a column."""
    for prefix in ("nrc", "en", "ctx", "native"):
        if col.startswith(f"{prefix}_"):
            return prefix
    return "autre"


def extract_meta_weights(meta: MetaStack) -> pd.DataFrame:
    """Return a tidy DataFrame of learned MetaStack weights by language, axis, and component."""
    return pd.DataFrame([
        {"lang": lang, "target": target, "component": comp, "weight": float(weight)}
        for lang, axes in meta.weights.items()
        for target, weights in axes.items()
        for comp, weight in weights.items()
    ])


def _standardise_components(scorer: object, comps: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Standardise each component using the fitted scorer stats."""
    return {t: pd.DataFrame({
        n: (c[t] - scorer.stats[n][t][0]) / scorer.stats[n][t][1]
        for n, c in comps.items()
        if n in scorer.stats and n not in set(getattr(scorer, "drop", {}).get(t, [])) and np.isfinite(scorer.stats[n][t][1])
    }) for t in config.TARGETS}


def compute_contributions(
    scorer: object, df: pd.DataFrame, comps: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Compute per-language component correlation with final prediction and leave-one-out ablation."""
    comps = scorer.components(df) if comps is None else comps
    lang = _language(df)
    z_by_target = _standardise_components(scorer, comps)
    kw = {"meta": getattr(scorer, "meta", None), "arousal_teacher_mix": getattr(scorer, "arousal_teacher_mix", 0.0),
          "fr_nrc_weight": getattr(scorer, "fr_nrc_weight", 0.0)}
    full_comb = combine_scores(z_by_target, comps, lang, **kw)
    rows = []
    for code in ("en", "fr"):
        mask = (lang == code).to_numpy()
        if not mask.any():
            continue
        for t in config.TARGETS:
            base = full_comb[t].iloc[mask].to_numpy(dtype=float)
            cands = ["bridge"] + [c for c in ("fr_nrc",) if c in z_by_target[t].columns] if (
                code == "fr" and "bridge" in comps
            ) else [c for c in z_by_target[t].columns if c != "transfer_sent"]
            for name in cands:
                ser = (comps["bridge"][t] if name == "bridge" else z_by_target[t][name]).iloc[mask].to_numpy(float)
                ok = np.isfinite(ser) & np.isfinite(base)
                if ok.sum() < 3 or np.std(ser[ok]) == 0.0:
                    continue
                corr_pred = float(np.corrcoef(ser[ok], base[ok])[0, 1])
                drop_names = ["transfer", "transfer_sent"] if name == "transfer" else [name]
                z_drop = {k: v.drop(columns=drop_names, errors="ignore") for k, v in z_by_target.items()}
                c_drop = {k: v for k, v in comps.items() if k not in drop_names}
                abl = combine_scores(z_drop, c_drop, lang, **kw)[t].iloc[mask].to_numpy(dtype=float)
                corr_abl = float(np.corrcoef(base, abl)[0, 1]) if np.std(abl) > 0.0 else 0.0
                rows.append({"lang": code, "target": t, "component": name,
                             "corr_with_pred": corr_pred, "corr_without": corr_abl, "ablation_drop": 1.0 - corr_abl})
    return pd.DataFrame(rows)


def extract_bridge_importance(bridge: object, top_k: int = 15) -> pd.DataFrame:
    """Extract top-k LightGBM gain importances per axis with feature family labels."""
    rows = []
    for t in config.TARGETS:
        cols = bridge._cols_for(t)
        lgbm = getattr(bridge.models[t], "lgbm", bridge.models[t])
        gains = np.asarray(lgbm.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = float(gains.sum()) or 1.0
        for rank, idx in enumerate(np.argsort(gains)[::-1][:top_k], start=1):
            rows.append({
                "target": t, "rank": rank, "feature": cols[idx],
                "family": feature_family(cols[idx]),
                "gain": float(gains[idx]), "gain_pct": 100.0 * float(gains[idx]) / total,
            })
    return pd.DataFrame(rows)


def compute_aggregates(df: pd.DataFrame, preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute text-free mean predictions and 95% CIs by parliament and by word-count bin."""
    wc = df[config.TEXT_COL].fillna("").astype(str).str.split().str.len()
    work = pd.DataFrame({
        "source": df["source"].astype(str),
        "length_bin": pd.cut(wc, bins=LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True),
        VAL: preds[VAL].to_numpy(dtype=float), ARO: preds[ARO].to_numpy(dtype=float),
    })

    def _agg(col: str) -> pd.DataFrame:
        return pd.DataFrame([
            {col: str(grp), "target": t, "n": len(sub), "mean": float(sub[t].mean()),
             "ci95": 1.96 * (float(sub[t].std(ddof=1)) if len(sub) > 1 else 0.0) / np.sqrt(max(len(sub), 1))}
            for grp, sub in work.groupby(col, observed=False) for t in config.TARGETS
        ])

    return _agg("source"), _agg("length_bin")


def _save_fig(fig: plt.Figure, title: str, out_path: Path) -> None:
    """Apply title, tight layout, save PNG, and close figure."""
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_meta_weights(weights_df: pd.DataFrame, out_path: Path) -> None:
    """Save bar chart of MetaStack learned weights for EN and FR."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, lang in enumerate(("en", "fr")):
        for j, t in enumerate(config.TARGETS):
            ax = axes[i, j]
            sub = weights_df[(weights_df["lang"] == lang) & (weights_df["target"] == t)].sort_values("weight")
            bars = ax.barh([COMP_FR.get(c, c) for c in sub["component"]], sub["weight"],
                           color="#2b6cb0" if j == 0 else "#c05621")
            ax.set_xlim(0.0, max(0.85, float(sub["weight"].max()) + 0.12))
            ax.set_title(f"{LANG_FR[lang]} - {AXIS_FR[t]}")
            ax.set_xlabel("Poids appris (simplexe)")
            for bar, val in zip(bars, sub["weight"]):
                ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    _save_fig(fig, "Poids appris du méta-modèle (MetaStack) par langue et par axe", out_path)


def plot_contributions(contrib_df: pd.DataFrame, out_path: Path) -> None:
    """Save component correlation and ablation drop chart for EN and FR."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for i, lang in enumerate(("en", "fr")):
        for j, t in enumerate(config.TARGETS):
            ax = axes[i, j]
            sub = contrib_df[(contrib_df["lang"] == lang) & (contrib_df["target"] == t)].sort_values("corr_with_pred")
            y = np.arange(len(sub))
            ax.barh(y - 0.18, sub["corr_with_pred"], height=0.35, label="Corr. avec prédiction finale", color="#2b6cb0")
            ax.barh(y + 0.18, sub["ablation_drop"], height=0.35, label="Perte 1 - r (ablation)", color="#c53030")
            ax.set_yticks(y)
            ax.set_yticklabels([COMP_FR.get(c, c) for c in sub["component"]])
            ax.set_title(f"{LANG_FR[lang]} - {AXIS_FR[t]}")
            ax.set_xlim(0.0, 1.05)
            ax.legend(fontsize=8, loc="lower right")
    _save_fig(fig, "Contribution et ablation des composantes sur sample_x_test (10 000 discours)", out_path)


def plot_bridge_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    """Save top-15 FrenchBridge feature importances colored by family."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for j, t in enumerate(config.TARGETS):
        ax, sub = axes[j], imp_df[imp_df["target"] == t].sort_values("gain_pct")
        ax.barh(sub["feature"], sub["gain_pct"], color=[FAMILY_COLORS.get(f, "#718096") for f in sub["family"]])
        ax.set_title(f"Pont français - {AXIS_FR[t]} (top 15)")
        ax.set_xlabel("Part du gain LightGBM (%)")
        ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[f]) for f in ("nrc", "en", "ctx", "native")]
    axes[1].legend(handles, ["nrc", "en", "ctx", "native"], title="Famille", loc="lower right", fontsize=8)
    _save_fig(fig, "Variables les plus importantes du pont français (gain LightGBM)", out_path)


def plot_aggregates(src_df: pd.DataFrame, len_df: pd.DataFrame, out_path: Path) -> None:
    """Save text-free aggregate predictions with 95% confidence intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (df_agg, col, title, label_map) in zip(
        axes, [(src_df, "source", "Par parlement", SOURCE_FR), (len_df, "length_bin", "Par tranche de longueur", {})],
    ):
        cats = list(dict.fromkeys(df_agg[col]))
        x = np.arange(len(cats))
        for offset, t, color in ((-0.16, VAL, "#2b6cb0"), (0.16, ARO, "#c05621")):
            sub = df_agg[df_agg["target"] == t].set_index(col).reindex(cats)
            ax.bar(x + offset, sub["mean"], width=0.3, yerr=sub["ci95"], capsize=4, label=AXIS_FR[t], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([label_map.get(c, c) for c in cats], rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Score prédit (échelle [0, 1])")
        ax.set_title(title)
        ax.legend(fontsize=8)
    _save_fig(fig, "Prédictions agrégées sans texte (moyenne et IC à 95 %)", out_path)


def run_explain(
    sample_path: Path = config.DATA_RAW / "sample_x_test.csv",
    ensemble_path: Path = config.MODELS_DIR / "ensemble_v6.joblib",
    meta_path: Path = META_MODEL_FILE,
    out_dir: Path = config.ROOT / "reports" / "figures",
) -> dict[str, pd.DataFrame]:
    """Run all v6 explainability analyses and write the 4 French figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta, scorer, df = MetaStack.load(meta_path), joblib.load(ensemble_path), pd.read_csv(sample_path)
    comps, preds = scorer.components(df), scorer.predict(df)
    res = {
        "weights": extract_meta_weights(meta),
        "contributions": compute_contributions(scorer, df, comps=comps),
        "bridge": extract_bridge_importance(scorer.bridge, top_k=15),
    }
    res["source"], res["length"] = compute_aggregates(df, preds)
    plot_meta_weights(res["weights"], out_dir / "explain_meta_weights.png")
    plot_contributions(res["contributions"], out_dir / "explain_contributions.png")
    plot_bridge_importance(res["bridge"], out_dir / "explain_bridge_importance.png")
    plot_aggregates(res["source"], res["length"], out_dir / "explain_aggregates.png")
    return res


def main() -> None:
    """CLI entry point for v6 explainability figures and summary tables."""
    p = argparse.ArgumentParser(description="Generate v6 explainability figures and summary tables.")
    p.add_argument("--sample", type=Path, default=config.DATA_RAW / "sample_x_test.csv")
    p.add_argument("--ensemble", type=Path, default=config.MODELS_DIR / "ensemble_v6.joblib")
    p.add_argument("--meta", type=Path, default=META_MODEL_FILE)
    p.add_argument("--out-dir", type=Path, default=config.ROOT / "reports" / "figures")
    a = p.parse_args()
    for name, frame in run_explain(a.sample, a.ensemble, a.meta, a.out_dir).items():
        print(f"\n=== {name.upper()} ===\n{frame.to_string(index=False)}")


if __name__ == "__main__":
    main()
