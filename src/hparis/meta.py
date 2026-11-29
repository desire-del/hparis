# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Supervised meta-model (stacking) replacing equal-weight averaging in `EnsembleScorer`.

Learns per-language, per-axis combinations of standardised ensemble components strictly from
human-annotated English corpora (EmoBank V/A and ParlaSent EN valence, sentences plus
word-weighted pseudo-speeches) via out-of-fold base predictions (`docs/V6_EXPERIMENTS.md`,
`docs/METHOD_V6.md`). Zero contest target info. Fitted by `meta_fit.py` into
`models/meta_stack.joblib`, loaded by `ensemble_build.py`, and called by `EnsembleScorer`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hparis import config

META_MODEL_FILE = config.MODELS_DIR / "meta_stack.joblib"
VAL, ARO = config.TARGETS

DEFAULT_COMPONENTS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        VAL: ("nrc", "emobank", "warriner", "vader", "transfer"),
        ARO: ("nrc", "emobank", "warriner", "nrc_peak", "lex_peak", "transfer", "glasgow", "nrc_ail"),
    },
    "fr": {VAL: ("nrc", "transfer"), ARO: ("nrc", "nrc_peak", "transfer")},
    "other": {VAL: ("nrc",), ARO: ("nrc", "nrc_peak")},
}

DEFAULT_LGB_META_PARAMS: dict = {
    "n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "num_leaves": 4,
    "min_child_samples": 150, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.9,
    "reg_alpha": 5.0, "reg_lambda": 50.0, "verbose": -1, "n_jobs": 2,
}


def fit_simplex_ridge(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, shrink: float = 0.05,
) -> np.ndarray:
    """Convex simplex weights solving `min mean_w((Xw - y)^2) + shrink * ||w - 1/p||^2`."""
    n, p = x.shape
    if p == 1:
        return np.array([1.0], dtype=float)
    sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, float)
    w_s = sw / float(np.sum(sw))
    xw, yw = x * np.sqrt(w_s)[:, None], y * np.sqrt(w_s)
    u = np.full(p, 1.0 / p, dtype=float)
    xtx, xty = xw.T @ xw, xw.T @ yw
    res = minimize(
        lambda w: float(w @ (xtx @ w) - 2.0 * (xty @ w) + shrink * ((w - u) @ (w - u))),
        u,
        jac=lambda w: 2.0 * (xtx @ w - xty + shrink * (w - u)),
        bounds=[(0.0, 1.0)] * p,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    return w / float(w.sum()) if float(w.sum()) > 0.0 else u


def weighted_ccc(y_true: np.ndarray, y_pred: np.ndarray, sw: np.ndarray | None = None) -> float:
    """Weighted Lin's Concordance Correlation Coefficient."""
    w = np.ones(len(y_true), dtype=float) if sw is None else np.asarray(sw, dtype=float)
    w = w / float(np.sum(w))
    mt, mp = float(np.sum(w * y_true)), float(np.sum(w * y_pred))
    dt, dp = y_true - mt, y_pred - mp
    denom = float(np.sum(w * dt * dt) + np.sum(w * dp * dp) + (mt - mp) ** 2)
    return float(2.0 * np.sum(w * dt * dp) / denom) if denom > 1e-12 else 0.0


def fit_simplex_ccc(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, shrink: float = 0.05,
) -> np.ndarray:
    """Convex simplex weights solving `min (1 - CCC(y, Xw)) + shrink * ||w - 1/p||^2`."""
    n, p = x.shape
    if p == 1:
        return np.array([1.0], dtype=float)
    sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, float)
    w_s, u = sw / float(np.sum(sw)), np.full(p, 1.0 / p, dtype=float)
    res = minimize(
        lambda w: (1.0 - weighted_ccc(y, x @ w, w_s)) + shrink * float((w - u) @ (w - u)),
        u,
        bounds=[(0.0, 1.0)] * p,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    return w / float(w.sum()) if float(w.sum()) > 0.0 else u


def fit_nonneg_ridge(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, alpha: float = 100.0,
) -> np.ndarray:
    """Non-negative Ridge weights (`w >= 0`), normalised to sum to 1."""
    n, p = x.shape
    if p == 1:
        return np.array([1.0], dtype=float)
    sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, float)
    sw_norm = sw / float(np.mean(sw))
    xw, yw = x * np.sqrt(sw_norm)[:, None], y * np.sqrt(sw_norm)
    xtx, xty = xw.T @ xw + alpha * np.eye(p), xw.T @ yw
    res = minimize(
        lambda w: 0.5 * float(w @ (xtx @ w)) - float(xty @ w),
        np.full(p, 1.0 / p, dtype=float),
        jac=lambda w: xtx @ w - xty,
        bounds=[(0.0, None)] * p,
        method="L-BFGS-B",
    )
    w = np.maximum(res.x, 0.0)
    return w / float(w.sum()) if float(w.sum()) > 0.0 else np.full(p, 1.0 / p, dtype=float)


def _fit_monotone_lgb(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None, seed: int,
) -> lgb.LGBMRegressor:
    """Regularised shallow LightGBM with positive monotonicity constraints."""
    params = {
        **DEFAULT_LGB_META_PARAMS,
        "min_child_samples": min(DEFAULT_LGB_META_PARAMS["min_child_samples"], max(5, len(y) // 4)),
        "monotone_constraints": [1] * x.shape[1],
        "random_state": seed,
    }
    return lgb.LGBMRegressor(**params).fit(x, y, sample_weight=sample_weight)


def _default_components() -> dict[str, dict[str, tuple[str, ...]]]:
    return {lang: dict(axes) for lang, axes in DEFAULT_COMPONENTS.items()}


@dataclass
class MetaStack:
    """Language-aware supervised meta-learner over standardised ensemble components."""

    mode: str = "simplex_ridge"
    shrink: float = 0.05
    alpha: float = 100.0
    fan_weight: float = 0.0
    components: dict[str, dict[str, tuple[str, ...]]] = field(default_factory=_default_components)
    seed: int = config.SEED
    models: dict[str, dict[str, object]] = field(default_factory=dict)
    weights: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    def _fit_one(self, x: np.ndarray, y: np.ndarray, sw: np.ndarray | None) -> tuple[object, np.ndarray]:
        if self.mode == "simplex_ridge":
            w = fit_simplex_ridge(x, y, sw, shrink=self.shrink)
            return w, w
        if self.mode == "simplex_ccc":
            w = fit_simplex_ccc(x, y, sw, shrink=self.shrink)
            return w, w
        if self.mode == "nonneg_ridge":
            w = fit_nonneg_ridge(x, y, sw, alpha=self.alpha)
            return w, w
        if self.mode == "lgb":
            m = _fit_monotone_lgb(x, y, sw, seed=self.seed)
            imp = np.asarray(m.feature_importances_, dtype=float)
            s = float(imp.sum())
            return m, (imp / s if s > 0.0 else np.full(x.shape[1], 1.0 / x.shape[1]))
        raise ValueError(f"Unknown MetaStack mode {self.mode!r}")

    def fit(
        self,
        x_by_target: dict[str, pd.DataFrame],
        y_by_target: dict[str, np.ndarray | pd.Series],
        sample_weight: dict[str, np.ndarray | pd.Series] | None = None,
        x_by_lang: dict[str, dict[str, pd.DataFrame]] | None = None,
    ) -> MetaStack:
        """Fit `en` and `fr` meta-models on standardised component tables; `other` stays NRC-only."""
        self.models = {lang: {} for lang in self.components}
        self.weights = {lang: {} for lang in self.components}
        for target in config.TARGETS:
            y = np.asarray(y_by_target[target], dtype=float)
            sw = None if sample_weight is None else np.asarray(sample_weight[target], dtype=float)
            for lang, axes in self.components.items():
                cols = list(axes[target])
                x_df = x_by_lang[lang][target] if (x_by_lang and lang in x_by_lang) else x_by_target[target]
                if lang == "other":
                    # No Italian human labels exist; keep equal weights over NRC-only cols.
                    w = np.full(len(cols), 1.0 / len(cols), dtype=float)
                    model: object = w
                else:
                    model, w = self._fit_one(x_df[cols].fillna(0.0).to_numpy(dtype=float), y, sw)
                self.models[lang][target] = model
                self.weights[lang][target] = {c: float(v) for c, v in zip(cols, w)}
        return self

    def _predict_block(self, z_df: pd.DataFrame, lang: str, target: str) -> np.ndarray:
        """Predict combined z-score for a language slice; NaN components default to 0.0."""
        cols, model = list(self.components[lang][target]), self.models[lang][target]
        mat = np.column_stack([
            z_df[c].fillna(0.0).to_numpy(dtype=float) if c in z_df.columns
            else np.zeros(len(z_df), dtype=float)
            for c in cols
        ])
        return mat @ model if isinstance(model, np.ndarray) else np.asarray(model.predict(mat), float)

    def predict(self, z_by_target: dict[str, pd.DataFrame], lang: pd.Series) -> dict[str, pd.Series]:
        """Combine standardised component DataFrames per language and target."""
        if not self.models:
            raise RuntimeError("MetaStack must be fitted (or loaded) before predict")
        out: dict[str, pd.Series] = {}
        lang_arr = lang.astype(str).to_numpy()
        for target in config.TARGETS:
            z_df = z_by_target[target]
            combined = np.zeros(len(z_df), dtype=float)
            for code in self.components:
                mask = lang_arr == code
                if not mask.any():
                    continue
                vals = self._predict_block(z_df.iloc[mask], code, target)
                if code == "fr" and self.fan_weight > 0.0 and "fan" in z_df.columns:
                    zf = z_df["fan"].iloc[mask].to_numpy(dtype=float)
                    vals = np.where(np.isfinite(zf), (1.0 - self.fan_weight) * vals + self.fan_weight * zf, vals)
                combined[mask] = vals
            out[target] = pd.Series(combined, index=z_df.index, dtype=float)
        return out

    def summary(self) -> str:
        """Human-readable summary of learned weights per language and axis."""
        lines = [f"MetaStack(mode={self.mode}, shrink={self.shrink}, fan_weight={self.fan_weight})"]
        for lang, axes in self.weights.items():
            for target, w in axes.items():
                axis = "valence" if target == VAL else "arousal"
                lines.append(f"  {lang:5s} {axis:7s}: " + ", ".join(f"{k}={v:.3f}" for k, v in w.items()))
        return "\n".join(lines)

    def save(self, path: Path = META_MODEL_FILE) -> None:
        """Persist the fitted meta-stack."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = META_MODEL_FILE) -> MetaStack:
        """Load a fitted meta-stack."""
        return joblib.load(path)
