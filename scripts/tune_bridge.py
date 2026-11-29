# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Cache the 50k English teacher and tune the French bridge (N4).

    python -u scripts/tune_bridge.py --cache
    python -u scripts/tune_bridge.py --grid
    python -u scripts/tune_bridge.py --eval
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis import validity_checks as validity
from hparis.bridge import FrenchBridge, arousal_bridge_columns, valence_bridge_columns
from hparis.ensemble import FRENCH, EnsembleScorer, _language
from hparis.groups import group_folds

EN_SOURCES = ("uk_commons", "us_congress")
CACHE_PATH = Path(os.environ.get("TEMP", "/tmp")) / "hparis_bridge_cache_50k.joblib"
VAL, ARO = config.TARGETS
BASE_LGB = {
    "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
    "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 5.0,
}


class _BlendWrapper:
    def __init__(self, m1, m2):
        self.m1, self.m2 = m1, m2

    def predict(self, x):
        return 0.5 * self.m1.predict(x) + 0.5 * self.m2.predict(x)


def build_cache(per_source: int = 25_000, out_path: Path = CACHE_PATH) -> None:
    """Sample English train speeches, compute the v6 teacher in batches, and cache to TEMP."""
    t0 = time.perf_counter()
    model = EnsembleScorer.load("models/ensemble_v6.joblib")
    model.bridge = None
    header = list(pd.read_csv(config.DATA_RAW / f"{config.TRAIN_FILE}.csv", nrows=0).columns)
    val_cols = valence_bridge_columns(header)
    aro_cols = arousal_bridge_columns(header)
    bcols = list(dict.fromkeys(val_cols + aro_cols))
    cols = list(dict.fromkeys(model.required_columns() + ["date", "source"] + bcols))

    rng = np.random.default_rng(config.SEED)
    parts = []
    train_csv = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    for chunk in pd.read_csv(train_csv, usecols=cols, chunksize=50_000):
        en_chunk = chunk[chunk["source"].isin(EN_SOURCES)]
        if len(en_chunk) > 0:
            parts.append(en_chunk.sample(frac=0.14, random_state=int(rng.integers(1 << 31))))
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=config.SEED)
    df = df.groupby("source").head(per_source).reset_index(drop=True)
    del parts

    teacher_parts = {VAL: [], ARO: []}
    for start in range(0, len(df), 10_000):
        batch = df.iloc[start:start + 10_000]
        comb = model._combine(model.components(batch), _language(batch))
        teacher_parts[VAL].append(comb[VAL].to_numpy(dtype=np.float32))
        teacher_parts[ARO].append(comb[ARO].to_numpy(dtype=np.float32))
    teacher = {t: np.concatenate(teacher_parts[t]) for t in config.TARGETS}

    keep = list(dict.fromkeys(bcols + ["source", "date"]))
    joblib.dump({"df_en": df[keep].copy(), "teacher": teacher,
                 "val_cols": val_cols, "aro_cols": aro_cols}, out_path, compress=3)
    print(f"Cached {len(df)} EN speeches in {time.perf_counter() - t0:.1f}s -> {out_path}")


def _make_ridge(alpha: float = 100.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def _oof_axis(
    x: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
    kind: str, lgb_params: dict | None = None, ridge_alpha: float = 100.0, seed: int = 42,
) -> tuple[float, float]:
    """Return (OOF Pearson r, elapsed seconds) for lgb, ridge, or 50/50 blend."""
    t0 = time.perf_counter()
    oof = np.zeros(len(y), dtype=np.float64)
    params = {**(lgb_params or BASE_LGB), "verbose": -1, "n_jobs": 4}
    for tr, va in folds:
        if kind == "lgb":
            oof[va] = lgb.LGBMRegressor(**params, random_state=seed).fit(x[tr], y[tr]).predict(x[va])
        elif kind == "ridge":
            oof[va] = _make_ridge(ridge_alpha).fit(x[tr], y[tr]).predict(x[va])
        elif kind == "blend":
            m_lgb = lgb.LGBMRegressor(**params, random_state=seed).fit(x[tr], y[tr])
            m_rdg = _make_ridge(ridge_alpha).fit(x[tr], y[tr])
            oof[va] = 0.5 * m_lgb.predict(x[va]) + 0.5 * m_rdg.predict(x[va])
    return float(np.corrcoef(oof, y)[0, 1]), time.perf_counter() - t0


def _subsample(df: pd.DataFrame, teacher: dict, n_total: int, seed: int = 42):
    if n_total >= len(df):
        return df, teacher
    per_src = n_total // 2
    idx = df.groupby("source", group_keys=False).apply(
        lambda g: g.sample(n=min(per_src, len(g)), random_state=seed),
        include_groups=False,
    ).index.to_numpy()
    idx = np.sort(idx)
    return df.iloc[idx].reset_index(drop=True), {t: v[idx] for t, v in teacher.items()}


def run_grid() -> None:
    """Screen LGBM hyperparameters, Ridge, and Ridge+LGBM on 15k speeches."""
    data = joblib.load(CACHE_PATH)
    df_15k, teacher_15k = _subsample(data["df_en"], data["teacher"], 15_000)
    folds = list(group_folds(df_15k, n_splits=3))
    x_v = df_15k[data["val_cols"]].to_numpy(dtype=np.float32)
    x_a = df_15k[data["aro_cols"]].to_numpy(dtype=np.float32)
    y_v, y_a = teacher_15k[VAL], teacher_15k[ARO]

    candidates = [
        ("baseline_l31_n400", BASE_LGB),
        ("l63_lr05_n500", {**BASE_LGB, "num_leaves": 63, "n_estimators": 500}),
        ("l63_lr03_n800", {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800}),
        ("l95_lr03_n800_mc30", {**BASE_LGB, "num_leaves": 95, "learning_rate": 0.03, "n_estimators": 800, "min_child_samples": 30}),
        ("l63_mc80_reg15", {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
                            "min_child_samples": 80, "reg_lambda": 15.0, "reg_alpha": 1.0, "colsample_bytree": 0.7}),
        ("l63_col06_reg10", {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
                             "colsample_bytree": 0.6, "reg_lambda": 10.0}),
        ("l63_col10_mc30", {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
                            "colsample_bytree": 1.0, "min_child_samples": 30}),
    ]
    print("=== Grid on 15k (3-fold sitting CV) ===", flush=True)
    for name, p in candidates:
        rv, tv = _oof_axis(x_v, y_v, folds, "lgb", p)
        ra, ta = _oof_axis(x_a, y_a, folds, "lgb", p)
        print(f"{name:22s} | V={rv:.4f} ({tv:.1f}s) | A={ra:.4f} ({ta:.1f}s)", flush=True)

    for alpha in (10.0, 100.0, 1000.0):
        rv, tv = _oof_axis(x_v, y_v, folds, "ridge", ridge_alpha=alpha)
        ra, ta = _oof_axis(x_a, y_a, folds, "ridge", ridge_alpha=alpha)
        print(f"ridge_alpha={alpha:<6.0f}     | V={rv:.4f} ({tv:.1f}s) | A={ra:.4f} ({ta:.1f}s)", flush=True)

    p_best = {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800}
    rv_b, tv_b = _oof_axis(x_v, y_v, folds, "blend", p_best, ridge_alpha=100.0)
    ra_b, ta_b = _oof_axis(x_a, y_a, folds, "blend", p_best, ridge_alpha=100.0)
    print(f"blend(l63+ridge100)    | V={rv_b:.4f} ({tv_b:.1f}s) | A={ra_b:.4f} ({ta_b:.1f}s)", flush=True)


def _fr_validity(df_en: pd.DataFrame, teacher: dict, df_fr: pd.DataFrame,
                 model_v6: EnsembleScorer, params_by_target: dict,
                 blend_targets: set[str] | None = None,
                 blend_alpha: float = 100.0) -> dict:
    """Fit bridge and run validity checks on French sample_x_test."""
    bridge = FrenchBridge(n_folds=3)
    bridge._resolve_columns(list(df_en.columns))
    folds = list(group_folds(df_en, n_splits=3))
    blend_set = blend_targets or set()
    t0 = time.perf_counter()
    for t in config.TARGETS:
        cols = bridge._cols_for(t)
        x = df_en[cols].to_numpy(dtype=np.float32)
        y = np.asarray(teacher[t], dtype=float)
        oof = np.zeros(len(y))
        p = {**params_by_target[t], "verbose": -1, "n_jobs": 4, "random_state": 42}
        use_blend = t in blend_set
        for tr, va in folds:
            pr = lgb.LGBMRegressor(**p).fit(x[tr], y[tr]).predict(x[va])
            if use_blend:
                pr = 0.5 * pr + 0.5 * _make_ridge(blend_alpha).fit(x[tr], y[tr]).predict(x[va])
            oof[va] = pr
        bridge.fidelity[t] = float(np.corrcoef(oof, y)[0, 1])
        bridge.scale[t] = (float(oof.mean()), float(oof.std()), float(y.mean()), float(y.std()))
        m_full = lgb.LGBMRegressor(**p).fit(x, y)
        bridge.models[t] = (
            _BlendWrapper(m_full, _make_ridge(blend_alpha).fit(x, y))
            if use_blend else m_full
        )
    elapsed = time.perf_counter() - t0
    model_v6.bridge = bridge
    chk = validity.run_checks(df_fr, model_v6.predict(df_fr))
    auc_row = chk[chk["check"] == "external_reaction"]
    len_a = chk[(chk["detail"] == "vs text length") & (chk["target"] == ARO)]
    len_v = chk[(chk["detail"] == "vs text length") & (chk["target"] == VAL)]
    return {
        "V": bridge.fidelity[VAL], "A": bridge.fidelity[ARO], "t": elapsed,
        "fr_auc": float(auc_row["value"].iloc[0]),
        "fr_a_len": float(len_a["value"].iloc[0]),
        "fr_v_len": float(len_v["value"].iloc[0]),
        "fr_ok": f"{int(chk['ok'].sum())}/{len(chk)}",
    }


def run_eval() -> None:
    """Evaluate sample sizes (15k, 30k, 50k), seed stability, and French validity."""
    data = joblib.load(CACHE_PATH)
    df_50k, t_50k = data["df_en"], data["teacher"]
    model_v6 = EnsembleScorer.load("models/ensemble_v6.joblib")
    from hparis.columns import REACTION_COLS
    test_path = config.DATA_RAW / "sample_x_test.csv"
    test_header = set(pd.read_csv(test_path, nrows=0).columns)
    need_cols = [c for c in dict.fromkeys(
        model_v6.required_columns() + list(REACTION_COLS)
        + ["log_n_words", "exclamation_density",
           "en_positive_frame_density", "en_thanks_density", "en_cooperation_density",
           "en_negative_frame_density", "en_confrontation_density", "en_emphasis_density",
           "en_intensifier_density"]
    ) if c in test_header]
    sample_test = pd.read_csv(test_path, usecols=need_cols)
    df_fr = sample_test[sample_test["source"].isin(FRENCH)].copy()

    p_val = {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
             "colsample_bytree": 0.6, "reg_lambda": 10.0}
    p_aro = {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
             "min_child_samples": 80, "reg_lambda": 15.0, "reg_alpha": 1.0, "colsample_bytree": 0.7}
    p_aro_fast = {**BASE_LGB, "num_leaves": 31, "learning_rate": 0.04, "n_estimators": 600,
                  "min_child_samples": 80, "reg_lambda": 15.0, "reg_alpha": 1.0, "colsample_bytree": 0.7}
    configs = [
        ("baseline_30k", 30_000, {VAL: BASE_LGB, ARO: BASE_LGB}, set()),
        ("lgb_axis_30k", 30_000, {VAL: p_val, ARO: p_aro}, set()),
        ("blendA_15k", 15_000, {VAL: p_val, ARO: p_aro}, {ARO}),
        ("blendA_30k", 30_000, {VAL: p_val, ARO: p_aro}, {ARO}),
        ("blendA_50k", 50_000, {VAL: p_val, ARO: p_aro}, {ARO}),
        ("blendA_fast50k", 50_000, {VAL: p_val, ARO: p_aro_fast}, {ARO}),
        ("blendVA_50k", 50_000, {VAL: p_val, ARO: p_aro}, {VAL, ARO}),
    ]
    print("=== Sample size & FR validity ===", flush=True)
    for name, n, pmap, bset in configs:
        df_sub, t_sub = _subsample(df_50k, t_50k, n)
        res = _fr_validity(df_sub, t_sub, df_fr, model_v6, pmap, bset)
        print(f"{name:16s} | V={res['V']:.4f} A={res['A']:.4f} ({res['t']:.1f}s) | "
              f"FR AUC={res['fr_auc']:.3f} A~len={res['fr_a_len']:.3f} V~len={res['fr_v_len']:.3f} ok={res['fr_ok']}",
              flush=True)

    print("=== 3-seed stability on 30k (blendA) ===", flush=True)
    df_30k, t_30k = _subsample(df_50k, t_50k, 30_000)
    folds_30k = list(group_folds(df_30k, n_splits=3))
    x_v, x_a = df_30k[data["val_cols"]].to_numpy(dtype=np.float32), df_30k[data["aro_cols"]].to_numpy(dtype=np.float32)
    for seed in (42, 43, 44):
        rv, _ = _oof_axis(x_v, t_30k[VAL], folds_30k, "lgb", p_val, seed=seed)
        ra, _ = _oof_axis(x_a, t_30k[ARO], folds_30k, "blend", p_aro, ridge_alpha=100.0, seed=seed)
        print(f"seed={seed} | V={rv:.4f} | A={ra:.4f}", flush=True)


def run_seeds() -> None:
    """Run fast 50k check and 3-seed stability on 30k (blendA)."""
    data = joblib.load(CACHE_PATH)
    df_50k, t_50k = data["df_en"], data["teacher"]
    model_v6 = EnsembleScorer.load("models/ensemble_v6.joblib")
    from hparis.columns import REACTION_COLS
    test_path = config.DATA_RAW / "sample_x_test.csv"
    test_header = set(pd.read_csv(test_path, nrows=0).columns)
    need_cols = [c for c in dict.fromkeys(
        model_v6.required_columns() + list(REACTION_COLS)
        + ["log_n_words", "exclamation_density",
           "en_positive_frame_density", "en_thanks_density", "en_cooperation_density",
           "en_negative_frame_density", "en_confrontation_density", "en_emphasis_density",
           "en_intensifier_density"]
    ) if c in test_header]
    df_fr = pd.read_csv(test_path, usecols=need_cols)
    df_fr = df_fr[df_fr["source"].isin(FRENCH)].copy()

    p_val = {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
             "colsample_bytree": 0.6, "reg_lambda": 10.0}
    p_aro = {**BASE_LGB, "num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800,
             "min_child_samples": 80, "reg_lambda": 15.0, "reg_alpha": 1.0, "colsample_bytree": 0.7}
    p_aro_fast = {**BASE_LGB, "num_leaves": 31, "learning_rate": 0.04, "n_estimators": 600,
                  "min_child_samples": 80, "reg_lambda": 15.0, "reg_alpha": 1.0, "colsample_bytree": 0.7}

    res = _fr_validity(df_50k, t_50k, df_fr, model_v6, {VAL: p_val, ARO: p_aro_fast}, {ARO})
    print(f"blendA_fast50k   | V={res['V']:.4f} A={res['A']:.4f} ({res['t']:.1f}s) | "
          f"FR AUC={res['fr_auc']:.3f} A~len={res['fr_a_len']:.3f} V~len={res['fr_v_len']:.3f} ok={res['fr_ok']}",
          flush=True)

    print("=== 3-seed stability on 30k (blendA) ===", flush=True)
    df_30k, t_30k = _subsample(df_50k, t_50k, 30_000)
    folds_30k = list(group_folds(df_30k, n_splits=3))
    x_v = df_30k[data["val_cols"]].to_numpy(dtype=np.float32)
    x_a = df_30k[data["aro_cols"]].to_numpy(dtype=np.float32)
    for seed in (42, 43, 44):
        rv, _ = _oof_axis(x_v, t_30k[VAL], folds_30k, "lgb", p_val, seed=seed)
        ra, _ = _oof_axis(x_a, t_30k[ARO], folds_30k, "blend", p_aro, ridge_alpha=100.0, seed=seed)
        print(f"seed={seed} | V={rv:.4f} | A={ra:.4f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--seeds", action="store_true")
    args = p.parse_args()
    if args.cache:
        build_cache()
    if args.grid:
        run_grid()
    if args.eval:
        run_eval()
    if args.seeds:
        run_seeds()


if __name__ == "__main__":
    main()
