# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""French bridge: carry the English model to French/Italian speeches through shared columns.

Per-axis regressors (`LGBM` for valence, 50/50 `LGBM + Ridge` for arousal; `docs/BRIDGE_TUNING.md`
N4: 50k EN gives OOF r=0.924 V / 0.766 A, FR A~length 0.034) learn the English teacher from
shared `nrc_*`, `en_*`, `ctx_*`, and non-reaction `native_*` columns (excluding `glove_mean_*`).
Fitted by `ensemble_fit.py` and invoked by `EnsembleScorer.predict` and `italy.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from hparis import config
from hparis.columns import DUPLICATE_COLS, GLOVE_PREFIX, REACTION_COLS
from hparis.groups import group_folds

BRIDGE_PREFIXES = ("nrc_", "glove_mean_", "en_", "ctx_")
_BASE_LGB = {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63,
             "subsample": 0.8, "subsample_freq": 1, "verbose": -1, "n_jobs": 2}
LGB_PARAMS = {**_BASE_LGB, "min_child_samples": 50, "colsample_bytree": 0.6, "reg_lambda": 10.0}
LGB_PARAMS_BY_TARGET = {
    config.TARGETS[0]: LGB_PARAMS,
    config.TARGETS[1]: {**_BASE_LGB, "min_child_samples": 80, "colsample_bytree": 0.7,
                        "reg_lambda": 15.0, "reg_alpha": 1.0},
}
_VAL_EN = frozenset({
    "en_positive_frame_density", "en_negative_frame_density", "en_negative_positive_frame_ratio",
    "en_thanks_density", "en_cooperation_density", "en_confrontation_density",
    "en_polite_address_density", "en_negation_density", "en_hedging_density", "en_certainty_density",
    "en_contrast_density", "en_conditional_density", "en_negation_first_third", "en_negation_last_third",
})
_ARO_EN = frozenset({
    "en_intensifier_density", "en_emphasis_density", "en_downtoner_density",
    "en_exclamation_sentence_fraction", "en_exclamation_last_quarter", "en_question_sentence_fraction",
    "en_question_last_quarter", "en_word_bigram_repetition", "en_negation_density",
    "en_confrontation_density", "en_certainty_density",
})
_ARO_CTX = frozenset({
    "ctx_intensifier_scope_hit_fraction", "ctx_intensifier_scope_magnitude_mean",
    "ctx_valence_abs_neutral_q90", "ctx_arousal_abs_neutral_q90", "ctx_lexical_emotional_magnitude_mean",
    "ctx_emotional_run_mean", "ctx_emotional_run_max", "ctx_arousal_mean_negative",
    "ctx_arousal_mean_positive", "ctx_arousal_abs_adjacent_change", "ctx_before_exclamation_arousal_mean",
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    "ctx_negation_scope_arousal_mean", "ctx_negation_scope_hit_fraction",
    "ctx_emotional_word_density_first_third", "ctx_emotional_word_density_last_third",
    "ctx_emotional_first_last_gap",
})
_ARO_NATIVE = frozenset({
    "native_exclamation_sentence_fraction", "native_exclamation_last_quarter",
    "native_question_sentence_fraction", "native_word_bigram_repetition",
    "native_negations_density", "native_punctuation_entropy",
})


class _RidgeLGBBlend:
    """Equal-weight average of a LightGBM regressor and a Ridge pipeline."""

    def __init__(self, lgbm: lgb.LGBMRegressor, ridge: object) -> None:
        self.lgbm, self.ridge = lgbm, ridge

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict average of LightGBM and Ridge."""
        return 0.5 * self.lgbm.predict(x) + 0.5 * self.ridge.predict(x)


def bridge_columns(columns: list[str]) -> list[str]:
    """Translation-based provided columns, without audience-reaction cues."""
    return [c for c in columns if c.startswith(BRIDGE_PREFIXES) and c not in set(REACTION_COLS)]


def _allowed_shared(columns: list[str], include_glove: bool) -> list[str]:
    banned = set(REACTION_COLS) | set(DUPLICATE_COLS)
    prefixes = BRIDGE_PREFIXES if include_glove else ("nrc_", "en_", "ctx_")
    return [c for c in columns if c.startswith(prefixes) and c not in banned]


def valence_bridge_columns(
    columns: list[str], include_native: bool = True, include_glove: bool = False,
) -> list[str]:
    """Valence-focused bridge columns (NRC V, framing/thanks/negation, optional native_*)."""
    banned = set(REACTION_COLS)
    out = [
        c for c in _allowed_shared(columns, include_glove)
        if c.startswith("nrc_V_") or c in ("nrc_hit_count_log", "nrc_word_coverage")
        or c in _VAL_EN
        or (c.startswith("ctx_") and any(k in c for k in ("valence", "positive", "negative", "negation")))
        or (include_glove and c.startswith(GLOVE_PREFIX))
    ]
    if include_native:
        out += [c for c in columns if c.startswith("native_") and c not in banned and c not in out]
    return out


def arousal_bridge_columns(
    columns: list[str], include_native: bool = True, include_glove: bool = False,
) -> list[str]:
    """Arousal-focused bridge columns (NRC A, intensifiers, emphasis, peaks, native_* cues)."""
    out = [
        c for c in _allowed_shared(columns, include_glove)
        if c.startswith("nrc_A_") or c in ("nrc_hit_count_log", "nrc_word_coverage")
        or c in _ARO_EN or c in _ARO_CTX or (include_glove and c.startswith(GLOVE_PREFIX))
    ]
    if include_native:
        out += [c for c in columns if c in _ARO_NATIVE and c not in out]
    return out


def _domain_weights(x_en: np.ndarray, x_fr: np.ndarray, clip_max: float) -> np.ndarray:
    """Clipped odds p/(1-p) from a regularised EN-vs-FR classifier (unsupervised)."""
    sc = StandardScaler().fit(np.vstack([x_en, x_fr]))
    y_dom = np.concatenate([np.zeros(len(x_en)), np.ones(len(x_fr))])
    clf = LogisticRegression(C=0.05, max_iter=500, random_state=config.SEED).fit(sc.transform(np.vstack([x_en, x_fr])), y_dom)
    p = np.clip(clf.predict_proba(sc.transform(x_en))[:, 1], 0.05, 0.95)
    w = np.clip((p / (1.0 - p)) / np.mean(p / (1.0 - p)), 1.0 / clip_max, clip_max)
    return w / np.mean(w)


def _fit_aligner(x_en: np.ndarray, x_fr: np.ndarray, mode: str) -> tuple[np.ndarray, object]:
    """Align EN features to FR distribution per-language; return (x_en_aligned, fr_transform)."""
    if mode == "zscore":
        return StandardScaler().fit_transform(x_en).astype(np.float32), StandardScaler().fit(x_fr)
    if mode == "quantile":
        n_q = min(500, len(x_en), len(x_fr))
        kw = {"n_quantiles": n_q, "output_distribution": "normal", "random_state": config.SEED}
        return QuantileTransformer(**kw).fit_transform(x_en).astype(np.float32), QuantileTransformer(**kw).fit(x_fr)
    if mode == "coral":
        mu_en, mu_fr = x_en.mean(axis=0), x_fr.mean(axis=0)
        ee, ve = np.linalg.eigh(np.cov(x_en, rowvar=False) + 1e-3 * np.eye(x_en.shape[1]))
        ef, vf = np.linalg.eigh(np.cov(x_fr, rowvar=False) + 1e-3 * np.eye(x_fr.shape[1]))
        inv_en = ve @ np.diag(1.0 / np.sqrt(np.maximum(ee, 1e-8))) @ ve.T
        sq_fr = vf @ np.diag(np.sqrt(np.maximum(ef, 1e-8))) @ vf.T
        return ((x_en - mu_en) @ inv_en @ sq_fr + mu_fr).astype(np.float32), None
    raise ValueError(f"Unknown domain_align mode {mode!r}")


@dataclass
class FrenchBridge:
    """Per-target regressor from shared bridge columns to the English combined score."""

    feature_cols: list[str] = field(default_factory=list)
    feature_cols_by_target: dict[str, list[str]] = field(default_factory=dict)
    axis_columns: bool = True
    include_native: bool = True
    include_glove: bool = False
    domain_weight: bool = False
    domain_clip: float = 2.0
    domain_align: str = "none"
    ridge_blend_targets: tuple[str, ...] = (config.TARGETS[1],)
    ridge_alpha: float = 100.0
    n_folds: int = 3
    seed: int = config.SEED
    models: dict = field(default_factory=dict)
    fidelity: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)
    aligners: dict = field(default_factory=dict)

    @property
    def all_feature_cols(self) -> list[str]:
        """Union of all input columns required across targets."""
        by_target = getattr(self, "feature_cols_by_target", {})
        if by_target:
            cols: list[str] = []
            for t in config.TARGETS:
                cols.extend(c for c in by_target.get(t, []) if c not in cols)
            return cols
        return list(self.feature_cols)

    def _cols_for(self, target: str) -> list[str]:
        return getattr(self, "feature_cols_by_target", {}).get(target, self.feature_cols)

    def _resolve_columns(self, columns: list[str]) -> None:
        if self.feature_cols:
            self.feature_cols_by_target = {t: list(self.feature_cols) for t in config.TARGETS}
            return
        fallback = _allowed_shared(columns, self.include_glove) or bridge_columns(columns)
        if self.axis_columns:
            self.feature_cols_by_target = {
                config.TARGETS[0]: valence_bridge_columns(columns, self.include_native, self.include_glove) or fallback,
                config.TARGETS[1]: arousal_bridge_columns(columns, self.include_native, self.include_glove) or fallback,
            }
        else:
            self.feature_cols_by_target = {t: list(fallback) for t in config.TARGETS}
        self.feature_cols = self.all_feature_cols

    def fit(self, df_en: pd.DataFrame, teacher: dict[str, pd.Series],
            df_fr: pd.DataFrame | None = None) -> FrenchBridge:
        """Fit on English speeches; optional `df_fr` enables unsupervised domain adaptation."""
        if not self.feature_cols_by_target:
            self._resolve_columns(list(df_en.columns))
        folds = list(group_folds(df_en, n_splits=self.n_folds))
        self.aligners = {}
        for t in config.TARGETS:
            cols = self._cols_for(t)
            x, sw = df_en[cols].to_numpy(dtype=np.float32), None
            if df_fr is not None and len(df_fr) > 0:
                x_fr = df_fr[cols].to_numpy(dtype=np.float32)
                if self.domain_weight:
                    sw = _domain_weights(x, x_fr, self.domain_clip)
                if self.domain_align != "none":
                    x, self.aligners[t] = _fit_aligner(x, x_fr, self.domain_align)
            y = np.asarray(teacher[t], dtype=float)
            oof = np.zeros(len(y))
            for tr, va in folds:
                sw_tr = sw[tr] if sw is not None else None
                oof[va] = self._fit_model(x[tr], y[tr], t, sw_tr).predict(x[va])
            self.fidelity[t] = float(np.corrcoef(oof, y)[0, 1])
            self.models[t] = self._fit_model(x, y, t, sw)
            full_pred = self.models[t].predict(x)
            self.scale[t] = (float(full_pred.mean()), float(full_pred.std()), float(y.mean()), float(y.std()))
        return self

    def _fit_model(self, x: np.ndarray, y: np.ndarray, target: str, sw: np.ndarray | None = None) -> object:
        params = LGB_PARAMS_BY_TARGET.get(target, LGB_PARAMS)
        lgbm = lgb.LGBMRegressor(**params, random_state=self.seed).fit(x, y, sample_weight=sw)
        if target in self.ridge_blend_targets:
            ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.ridge_alpha))
            ridge.fit(x, y, **({"ridge__sample_weight": sw} if sw is not None else {}))
            return _RidgeLGBBlend(lgbm, ridge)
        return lgbm

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bridged score on the teacher scale, spread shrunk by the measured fidelity."""
        out = {}
        for t in config.TARGETS:
            x = df[self._cols_for(t)].to_numpy(dtype=np.float32)
            aligner = getattr(self, "aligners", {}).get(t)
            if aligner is not None:
                x = aligner.transform(x).astype(np.float32)
            o_mu, o_sd, t_mu, t_sd = self.scale[t]
            # Shrink predicted spread by OOF fidelity r (regression to the mean).
            out[t] = t_mu + self.fidelity[t] * t_sd * ((self.models[t].predict(x) - o_mu) / o_sd)
        return pd.DataFrame(out, index=df.index)
