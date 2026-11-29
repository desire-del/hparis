# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Feature-transfer scorer trained on human-annotated English corpora via NRC/CTX/EN columns.

Trains a hybrid RidgeCV + regularised LightGBM scorer from scratch on English-translation
columns (`nrc_*`, `ctx_*`, `en_*` + 11 length-free interactions) recomputed on EmoBank and
ParlaSent EN (`docs/FEATURE_TRANSFER.md`, `docs/TRANSFER_EXPERIMENTS.md`).
Valence uses `QuantileTransformer` alignment; arousal uses `StandardScaler` Z-alignment.
Fitted by `transfer_fit.py` -> `models/transfer.joblib`, consumed by `EnsembleScorer` (FR/IT)
and `TransferSentenceScorer` (EN).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from hparis import config
from hparis.features_extra import (
    EN_ARO_COLS,
    EN_TRANSFER_COLS,
    EN_VAL_COLS,
    IX_COLS,
    add_interaction_features,
)
from hparis.features_repro import (
    DEFAULT_NRC_VERSION,
    NRC_21_COLS,
    NRC_CTX_NOLEN_COLS,
    NRC_R75_COLS,
    NRC_R95_CLEAN_COLS,
    NRC_R95_COLS,
    NRC_R95_NOQ90_COLS,
)

TRANSFER_MODEL_FILE = config.MODELS_DIR / "transfer.joblib"
RAW_V2_COLS: list[str] = list(dict.fromkeys(NRC_R95_NOQ90_COLS + EN_TRANSFER_COLS))
VAL_V2_COLS: list[str] = NRC_R95_NOQ90_COLS + EN_VAL_COLS + IX_COLS
ARO_V2_COLS: list[str] = NRC_R95_NOQ90_COLS + EN_ARO_COLS + IX_COLS

FEATURE_PRESETS: dict[str, list[str]] = {
    "v2_en51": RAW_V2_COLS,
    "r95_36": NRC_R95_NOQ90_COLS,
    "r95_41": NRC_R95_CLEAN_COLS,
    "r95": NRC_R95_COLS,
    "nolen58": NRC_CTX_NOLEN_COLS,
    "r75": NRC_R75_COLS,
    "core21": NRC_21_COLS,
}
DEFAULT_FEATURE_PRESET = "v2_en51"
DEFAULT_ALPHAS = tuple(float(a) for a in np.logspace(-1, 4, 25))
DEFAULT_LGB_PARAMS: dict = {
    "n_estimators": 350, "learning_rate": 0.025, "max_depth": 4, "num_leaves": 12,
    "min_child_samples": 80, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
    "reg_alpha": 2.0, "reg_lambda": 20.0, "verbose": -1, "n_jobs": 2,
}


def _rescale_to(values: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    """Affine-rescale `values` to match `(target_mean, target_std)`."""
    sd = float(np.std(values))
    if sd <= 0.0:
        return np.full_like(values, target_mean, dtype=float)
    return (values - float(np.mean(values))) / sd * target_std + target_mean


def _make_scaler(mode: str, n_rows: int, seed: int):
    """Instantiate a StandardScaler or normal QuantileTransformer safely for any sample size."""
    if mode == "quantile":
        nq = max(2, min(500, n_rows))
        return QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=seed)
    return StandardScaler()


class RidgeLgbHybrid:
    """Single-axis regressor: pure RidgeCV, 3-fold CV stack, or 50/50 convex blend with LGB."""

    def __init__(
        self,
        mode: str = "stack",
        alphas: tuple[float, ...] = DEFAULT_ALPHAS,
        ridge_weight: float = 0.5,
        seed: int = config.SEED,
    ):
        self.mode = mode
        self.alphas = alphas
        self.ridge_weight = ridge_weight
        self.seed = seed
        self.ridge: RidgeCV | None = None
        self.lgb: lgb.LGBMRegressor | None = None
        self.meta: RidgeCV | None = None

    def _new_lgb(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(**DEFAULT_LGB_PARAMS, random_state=self.seed)

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> RidgeLgbHybrid:
        """Fit RidgeCV and (unless mode == 'ridge') regularised LightGBM."""
        self.ridge = RidgeCV(alphas=self.alphas).fit(x, y, sample_weight=sample_weight)
        if self.mode == "ridge":
            return self
        if self.mode == "stack":
            n_splits = min(3, max(2, len(y) // 10))
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            oof = np.zeros((len(y), 2), dtype=float)
            for itr, iva in kf.split(x):
                sw_i = sample_weight[itr] if sample_weight is not None else None
                oof[iva, 0] = RidgeCV(alphas=self.alphas).fit(x[itr], y[itr], sample_weight=sw_i).predict(x[iva])
                oof[iva, 1] = self._new_lgb().fit(x[itr], y[itr], sample_weight=sw_i).predict(x[iva])
            self.meta = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(oof, y, sample_weight=sample_weight)
        self.lgb = self._new_lgb().fit(x, y, sample_weight=sample_weight)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict target values for scaled feature matrix `x`."""
        pr = self.ridge.predict(x)
        if self.mode == "ridge" or self.lgb is None:
            return pr
        pl = self.lgb.predict(x)
        if self.mode == "stack" and self.meta is not None:
            return self.meta.predict(np.column_stack([pr, pl]))
        return self.ridge_weight * pr + (1.0 - self.ridge_weight) * pl


@dataclass
class TransferScorer:
    """Feature-transfer scorer on provided `nrc_*`, `ctx_*` and `en_*` columns."""

    feature_cols: list[str] = field(default_factory=lambda: list(RAW_V2_COLS))
    val_cols: list[str] | None = None
    aro_cols: list[str] | None = None
    lexicon_version: str = DEFAULT_NRC_VERSION
    val_mode: str = "stack"
    aro_mode: str = "blend"
    val_align: str = "quantile"
    aro_align: str = "z"
    parlasent_weight: float = 2.0
    use_interactions: bool = True
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    seed: int = config.SEED
    models: dict[str, RidgeLgbHybrid] = field(default_factory=dict)
    train_scalers: dict[str, object] = field(default_factory=dict)
    target_scalers: dict[str, object] | None = None

    def _resolved_cols(self) -> tuple[list[str], list[str]]:
        if self.val_cols is not None and self.aro_cols is not None:
            return self.val_cols, self.aro_cols
        if self.feature_cols == RAW_V2_COLS and self.use_interactions:
            return VAL_V2_COLS, ARO_V2_COLS
        extra = IX_COLS if self.use_interactions and "nrc_V_mean" in self.feature_cols else []
        cols = list(dict.fromkeys(self.feature_cols + extra))
        return cols, cols

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.use_interactions and "nrc_V_mean" in df.columns and IX_COLS[0] not in df.columns:
            return add_interaction_features(df)
        return df

    def _matrix(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return df[cols].fillna(0.0).to_numpy(dtype=float)

    def fit(
        self,
        x_eb: pd.DataFrame,
        y_eb_v: np.ndarray | pd.Series,
        y_eb_a: np.ndarray | pd.Series,
        x_ps: pd.DataFrame | None = None,
        y_ps_v: np.ndarray | pd.Series | None = None,
        sample_weight_eb: np.ndarray | None = None,
        sample_weight_ps: np.ndarray | None = None,
    ) -> TransferScorer:
        """Fit valence (EmoBank + optional rescaled ParlaSent) and arousal (EmoBank) models."""
        val_t, aro_t = config.TARGETS
        v_cols, a_cols = self._resolved_cols()
        eb_df = self._prepare(x_eb)
        xv_eb, xa_eb = self._matrix(eb_df, v_cols), self._matrix(eb_df, a_cols)
        yv_eb, ya_eb = np.asarray(y_eb_v, dtype=float), np.asarray(y_eb_a, dtype=float)
        sw_eb = np.ones(len(yv_eb)) if sample_weight_eb is None else np.asarray(sample_weight_eb, float)

        if x_ps is not None and y_ps_v is not None:
            ps_df = self._prepare(x_ps)
            yv_ps = _rescale_to(np.asarray(y_ps_v, float), float(yv_eb.mean()), float(yv_eb.std()))
            x_val = np.vstack([xv_eb, self._matrix(ps_df, v_cols)])
            y_val = np.concatenate([yv_eb, yv_ps])
            sw_p = np.full(len(yv_ps), self.parlasent_weight) if sample_weight_ps is None else np.asarray(sample_weight_ps, float)
            sw_val = np.concatenate([sw_eb, sw_p])
        else:
            x_val, y_val, sw_val = xv_eb, yv_eb, sw_eb

        sc_v = _make_scaler(self.val_align, len(x_val), self.seed).fit(x_val)
        sc_a = _make_scaler(self.aro_align, len(xa_eb), self.seed).fit(xa_eb)
        self.train_scalers = {val_t: sc_v, aro_t: sc_a}
        self.models = {
            val_t: RidgeLgbHybrid(self.val_mode, self.alphas, seed=self.seed).fit(sc_v.transform(x_val), y_val, sw_val),
            aro_t: RidgeLgbHybrid(self.aro_mode, self.alphas, seed=self.seed).fit(sc_a.transform(xa_eb), ya_eb, sw_eb),
        }
        self.target_scalers = None
        return self

    def fit_target_scaler(self, df: pd.DataFrame) -> TransferScorer:
        """Fit unsupervised target-domain scalers on unlabeled parliamentary speeches."""
        val_t, aro_t = config.TARGETS
        v_cols, a_cols = self._resolved_cols()
        prep = self._prepare(df)
        self.target_scalers = {
            val_t: _make_scaler(self.val_align, len(prep), self.seed).fit(self._matrix(prep, v_cols)),
            aro_t: _make_scaler(self.aro_align, len(prep), self.seed).fit(self._matrix(prep, a_cols)),
        }
        return self

    @property
    def target_scaler(self):
        """Backward-compatible alias indicating whether target-domain alignment is fitted."""
        return self.target_scalers

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict valence and arousal from the provided columns of `df`."""
        val_t, aro_t = config.TARGETS
        v_cols, a_cols = self._resolved_cols()
        prep = self._prepare(df)
        out = {}
        for target, cols in ((val_t, v_cols), (aro_t, a_cols)):
            x = self._matrix(prep, cols)
            scaler = self.target_scalers[target] if self.target_scalers is not None else self.train_scalers[target]
            out[target] = self.models[target].predict(scaler.transform(x))
        return pd.DataFrame(out, index=df.index)

    def save(self, path: Path = TRANSFER_MODEL_FILE) -> None:
        """Persist the fitted transfer scorer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = TRANSFER_MODEL_FILE) -> TransferScorer:
        """Load a fitted transfer scorer."""
        return joblib.load(path)
