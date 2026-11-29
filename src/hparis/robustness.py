# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Robustness, fairness, stability, and cross-parliament transfer analyses for v6.

Evaluates subgroup distributions (parliament, decade, length bin), multi-seed `FrenchBridge`
and bootstrap `MetaStack` stability, and UK-vs-US cross-parliament transfer (`docs/ROBUSTNESS_V6.md`
N12: UK-only and US-only bridges agree at 0.95 on FR; meta weights std <= 0.02).
Offline audit module calling `validity.run_checks`, `FrenchBridge`, and `meta_fit`.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis import config
from hparis import validity_checks as validity
from hparis.bridge import FrenchBridge
from hparis.ensemble_text import _language
from hparis.meta import DEFAULT_COMPONENTS, MetaStack
from hparis.meta_fit import _assemble_training

VAL, ARO = config.TARGETS
LENGTH_BINS = [0.0, 10.0, 30.0, 100.0, np.inf]
LENGTH_LABELS = ["<=10", "11-30", "31-100", ">100"]


def add_analysis_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `decade` and `length_bin` grouping columns without mutating `df`."""
    out = df.copy()
    if "date" in out.columns:
        years = pd.to_datetime(out["date"], errors="coerce").dt.year
        out["decade"] = np.where(years.notna(), (years // 10 * 10).astype("Int64").astype(str) + "s", "unknown")
    if "log_n_words" in out.columns:
        n_words = np.expm1(out["log_n_words"].clip(lower=0.0))
        out["length_bin"] = pd.cut(n_words, bins=LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True).astype(str)
    return out


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = 400, seed: int = config.SEED,
) -> tuple[float, float, float, float]:
    """Return (mean, std, ci_low_95, ci_high_95) for a 1D numeric array."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    mean, std = float(np.mean(arr)), float(np.std(arr))
    if len(arr) == 1:
        return (mean, 0.0, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (mean, std, float(lo), float(hi))


def _extract_check_metric(checks: pd.DataFrame, check_name: str, detail: str | None = None, target: str | None = None) -> float:
    """Extract a single numeric metric value from a `validity.run_checks` table."""
    m = checks["check"] == check_name
    if detail is not None:
        m &= checks["detail"].astype(str).str.contains(detail, regex=False)
    if target is not None:
        m &= checks["target"] == target
    sub = checks.loc[m, "value"]
    return float(sub.iloc[0]) if len(sub) else np.nan


def evaluate_subgroups(
    df: pd.DataFrame, scores: pd.DataFrame, group_col: str, n_boot: int = 400, seed: int = config.SEED,
) -> pd.DataFrame:
    """Compute score distribution (mean, std, 95% CI) and validity checks per subgroup."""
    rows = []
    for gval, idx in df.groupby(group_col, observed=False).groups.items():
        sub_df, sub_sc = df.loc[idx], scores.loc[idx]
        checks = validity.run_checks(sub_df, sub_sc)
        n_ok = int(checks["ok"].fillna(False).sum())
        n_tot = int(checks["ok"].notna().sum())
        v_stats = bootstrap_mean_ci(sub_sc[VAL].to_numpy(), n_boot=n_boot, seed=seed)
        a_stats = bootstrap_mean_ci(sub_sc[ARO].to_numpy(), n_boot=n_boot, seed=seed)
        auc_react = _extract_check_metric(checks, "external_reaction")
        rho_va = _extract_check_metric(checks, "discriminant", detail="valence vs arousal")
        rho_alen = _extract_check_metric(checks, "discriminant", detail="vs text length", target=ARO)
        rho_vlen = _extract_check_metric(checks, "discriminant", detail="vs text length", target=VAL)
        flags = []
        if np.isfinite(auc_react) and auc_react <= 0.5:
            flags.append("auc_react<=0.5")
        if np.isfinite(rho_alen) and abs(rho_alen) >= validity.MAX_ABS_RHO_LENGTH:
            flags.append("|rho_A_len|>=0.3")
        if np.isfinite(rho_vlen) and abs(rho_vlen) >= validity.MAX_ABS_RHO_LENGTH:
            flags.append("|rho_V_len|>=0.3")
        if n_tot > 0 and n_ok < n_tot - 1:
            flags.append("low_validity")
        rows.append({
            "group_by": group_col, "group": str(gval), "n": len(sub_df),
            "v_mean": v_stats[0], "v_std": v_stats[1], "v_ci_lo": v_stats[2], "v_ci_hi": v_stats[3],
            "a_mean": a_stats[0], "a_std": a_stats[1], "a_ci_lo": a_stats[2], "a_ci_hi": a_stats[3],
            "checks_ok": n_ok, "checks_tot": n_tot,
            "auc_reaction": auc_react, "rho_va": rho_va, "rho_v_len": rho_vlen, "rho_a_len": rho_alen,
            "flags": ",".join(flags) if flags else "ok",
        })
    return pd.DataFrame(rows)


def _bridge_kwargs_from(bridge: FrenchBridge | None) -> dict:
    """Copy column-selection and Ridge-blend hyperparameters from a fitted bridge."""
    if bridge is None:
        return {}
    return {
        "axis_columns": getattr(bridge, "axis_columns", True),
        "include_native": getattr(bridge, "include_native", True),
        "include_glove": getattr(bridge, "include_glove", False),
        "ridge_blend_targets": getattr(bridge, "ridge_blend_targets", (ARO,)),
        "ridge_alpha": getattr(bridge, "ridge_alpha", 100.0),
    }


def bridge_seed_stability(
    df_en: pd.DataFrame, teacher: dict[str, pd.Series], df_fr: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 123, 999), bridge_kwargs: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit `FrenchBridge` with multiple seeds and measure pairwise FR prediction correlation."""
    kw = bridge_kwargs or {}
    preds, fid_rows = {}, []
    for s in seeds:
        br = FrenchBridge(seed=s, **kw).fit(df_en, teacher)
        preds[s] = br.predict(df_fr)
        fid_rows.append({"seed": s, "fid_valence": br.fidelity[VAL], "fid_arousal": br.fidelity[ARO]})
    pair_rows = []
    for s1, s2 in combinations(seeds, 2):
        for t in config.TARGETS:
            p1, p2 = preds[s1][t].to_numpy(float), preds[s2][t].to_numpy(float)
            pair_rows.append({
                "seed_a": s1, "seed_b": s2, "target": t,
                "pearson": float(np.corrcoef(p1, p2)[0, 1]),
                "spearman": float(spearmanr(p1, p2).statistic),
                "mae": float(np.mean(np.abs(p1 - p2))),
            })
    return pd.DataFrame(fid_rows), pd.DataFrame(pair_rows)


def meta_bootstrap_stability(
    bundle: dict[str, dict], seeds: tuple[int, ...] = (42, 123, 999),
    mode: str = "simplex_ridge", shrink: float = 0.05, alpha: float = 100.0,
) -> pd.DataFrame:
    """Refit `MetaStack` on bootstrap resamples of human OOF data; return weight mean and std."""
    x_en, y_en, sw_en, _ = _assemble_training(bundle, use_pseudo=True, exclude_fold=None, transfer_col="transfer_sent")
    x_fr, _, _, _ = _assemble_training(bundle, use_pseudo=True, exclude_fold=None, transfer_col="transfer")
    weight_rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        xb_en, yb_en, swb_en, xb_fr = {}, {}, {}, {}
        for t in config.TARGETS:
            idx = rng.integers(0, len(y_en[t]), size=len(y_en[t]))
            xb_en[t] = x_en[t].iloc[idx].reset_index(drop=True)
            yb_en[t] = y_en[t][idx]
            swb_en[t] = sw_en[t][idx]
            idx_fr = rng.integers(0, len(x_fr[t]), size=len(x_fr[t]))
            xb_fr[t] = x_fr[t].iloc[idx_fr].reset_index(drop=True)
        meta = MetaStack(mode=mode, shrink=shrink, alpha=alpha).fit(xb_en, yb_en, swb_en, x_by_lang={"fr": xb_fr})
        for lang in ("en", "fr"):
            for t in config.TARGETS:
                cols = DEFAULT_COMPONENTS[lang][t]
                w_map = meta.weights.get(lang, {}).get(t, {})
                for col in cols:
                    weight_rows.append({
                        "seed": s, "lang": lang, "target": t,
                        "component": col, "weight": float(w_map.get(col, 0.0)),
                    })
    wdf = pd.DataFrame(weight_rows)
    return wdf.groupby(["lang", "target", "component"], as_index=False)["weight"].agg(["mean", "std", "min", "max"]).reset_index()


def cross_parliament_transfer(
    df_en: pd.DataFrame, teacher: dict[str, pd.Series], df_fr: pd.DataFrame | None = None,
    bridge_kwargs: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train bridge on UK-only, US-only, and joint UK+US; evaluate cross-parliament fidelity."""
    kw = bridge_kwargs or {}
    uk_mask = (df_en["source"] == "uk_commons").to_numpy()
    us_mask = (df_en["source"] == "us_congress").to_numpy()
    splits = {"uk_only": uk_mask, "us_only": us_mask, "joint": uk_mask | us_mask}
    models = {}
    for name, mask in splits.items():
        sub_df = df_en.loc[mask].reset_index(drop=True)
        sub_t = {t: pd.Series(np.asarray(teacher[t])[mask], index=sub_df.index) for t in config.TARGETS}
        models[name] = FrenchBridge(**kw).fit(sub_df, sub_t)

    rows = []
    for train_name, br in models.items():
        for eval_name, mask in (("uk_commons", uk_mask), ("us_congress", us_mask)):
            sub_df = df_en.loc[mask].reset_index(drop=True)
            pred = br.predict(sub_df)
            for t in config.TARGETS:
                y_true = np.asarray(teacher[t])[mask]
                y_pred = pred[t].to_numpy(float)
                rows.append({
                    "train_regime": train_name, "eval_parliament": eval_name, "target": t,
                    "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
                    "spearman_rho": float(spearmanr(y_true, y_pred).statistic),
                    "oof_fidelity": float(br.fidelity[t]),
                })

    fr_rows = []
    if df_fr is not None and len(df_fr) > 0:
        fr_preds = {name: br.predict(df_fr) for name, br in models.items()}
        for a, b in combinations(models.keys(), 2):
            for t in config.TARGETS:
                p1, p2 = fr_preds[a][t].to_numpy(float), fr_preds[b][t].to_numpy(float)
                fr_rows.append({
                    "regime_a": a, "regime_b": b, "target": t,
                    "fr_pearson": float(np.corrcoef(p1, p2)[0, 1]),
                    "fr_spearman": float(spearmanr(p1, p2).statistic),
                })
    return pd.DataFrame(rows), pd.DataFrame(fr_rows)


def compute_teacher_scores(model, df_en: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute the English teacher score (`_combine` without bridge) for bridge fitting."""
    orig_bridge = model.bridge
    model.bridge = None
    try:
        return model._combine(model.components(df_en), _language(df_en))
    finally:
        model.bridge = orig_bridge
