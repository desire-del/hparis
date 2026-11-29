# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Feature-transfer scorer: train on human-annotated English corpora via NRC/CTX columns.

Trains from scratch a regularised linear model (RidgeCV) mapping length-free `nrc_*` and
`ctx_*` features (recomputed with NRC VAD v1 on EmoBank and ParlaSent EN) to human valence
and arousal ratings, then predicts on parliamentary speeches (FR and EN) using the columns
provided by the organisers.

Optional unsupervised target-domain z-standardisation (`fit_target_scaler`) removes the
affine distribution shift between NRC VAD v1 (sentences) and the organisers' NRC columns
(full speeches, higher coverage).

    python -m hparis.transfer                      # train & evaluate, save models/transfer.joblib
    python -m hparis.transfer --features r75       # restrict to 27 high-correlation columns
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis.features_repro import (
    NRC_21_COLS,
    NRC_CTX_NOLEN_COLS,
    NRC_R75_COLS,
    extract_nrc_ctx,
    load_nrc_vad,
)

TRANSFER_MODEL_FILE = config.MODELS_DIR / "transfer.joblib"
FEATURE_PRESETS: dict[str, list[str]] = {
    "nolen58": NRC_CTX_NOLEN_COLS,
    "r75": NRC_R75_COLS,
    "core21": NRC_21_COLS,
}
DEFAULT_ALPHAS = tuple(float(a) for a in np.logspace(-1, 4, 25))


def _rescale_to(values: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    """Affine-rescale `values` to match `(target_mean, target_std)`."""
    sd = float(np.std(values))
    if sd <= 0.0:
        return np.full_like(values, target_mean, dtype=float)
    return (values - float(np.mean(values))) / sd * target_std + target_mean


@dataclass
class TransferScorer:
    """Ridge feature-transfer scorer on provided `nrc_*` and `ctx_*` columns."""

    feature_cols: list[str] = field(default_factory=lambda: list(NRC_CTX_NOLEN_COLS))
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    models: dict[str, RidgeCV] = field(default_factory=dict)
    train_scalers: dict[str, StandardScaler] = field(default_factory=dict)
    target_scaler: StandardScaler | None = None

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Extract `feature_cols` as a finite float array."""
        return df[self.feature_cols].fillna(0.0).to_numpy(dtype=float)

    def fit(
        self,
        x_eb: pd.DataFrame,
        y_eb_v: np.ndarray | pd.Series,
        y_eb_a: np.ndarray | pd.Series,
        x_ps: pd.DataFrame | None = None,
        y_ps_v: np.ndarray | pd.Series | None = None,
    ) -> TransferScorer:
        """Fit valence (EmoBank + optional rescaled ParlaSent) and arousal (EmoBank) models."""
        val_t, aro_t = config.TARGETS
        x_eb_arr = self._matrix(x_eb)
        yv_eb = np.asarray(y_eb_v, dtype=float)
        ya_eb = np.asarray(y_eb_a, dtype=float)

        if x_ps is not None and y_ps_v is not None:
            yv_ps = _rescale_to(np.asarray(y_ps_v, dtype=float), float(yv_eb.mean()), float(yv_eb.std()))
            x_val = np.vstack([x_eb_arr, self._matrix(x_ps)])
            y_val = np.concatenate([yv_eb, yv_ps])
        else:
            x_val, y_val = x_eb_arr, yv_eb

        sc_v = StandardScaler().fit(x_val)
        sc_a = StandardScaler().fit(x_eb_arr)
        self.train_scalers = {val_t: sc_v, aro_t: sc_a}
        self.models = {
            val_t: RidgeCV(alphas=self.alphas).fit(sc_v.transform(x_val), y_val),
            aro_t: RidgeCV(alphas=self.alphas).fit(sc_a.transform(x_eb_arr), ya_eb),
        }
        self.target_scaler = None
        return self

    def fit_target_scaler(self, df: pd.DataFrame) -> TransferScorer:
        """Fit an unsupervised scaler on unlabeled parliamentary speeches for domain alignment."""
        self.target_scaler = StandardScaler().fit(self._matrix(df))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict valence and arousal from the provided columns of `df`."""
        x = self._matrix(df)
        out = {}
        for target in config.TARGETS:
            scaler = self.target_scaler if self.target_scaler is not None else self.train_scalers[target]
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


def evaluate_human_benchmarks(
    x_eb: pd.DataFrame,
    eb: pd.DataFrame,
    x_ps: pd.DataFrame,
    ps: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, float]:
    """Evaluate EmoBank held-out test (V, A) and 5-fold grouped ParlaSent OOF (3 & 6 levels)."""
    from hparis.benchmarks import spearman

    tr = eb["split"].isin(["train", "dev"]).to_numpy()
    te = (eb["split"] == "test").to_numpy()
    six = ps["valence_6"].notna().to_numpy()
    val_t, aro_t = config.TARGETS

    # Honest 5-fold grouped OOF on ParlaSent (EmoBank train+dev + ParlaSent train fold)
    gkf = GroupKFold(n_splits=config.N_FOLDS)
    oof = np.zeros(len(ps), dtype=float)
    groups = ps["document_id"].astype(str)
    for itr, iva in gkf.split(x_ps, ps["valence_ord"], groups):
        fold_model = TransferScorer(feature_cols=feature_cols).fit(
            x_eb.loc[tr], eb.loc[tr, "V"], eb.loc[tr, "A"],
            x_ps.iloc[itr], ps["valence_ord"].iloc[itr],
        )
        oof[iva] = fold_model.predict(x_ps.iloc[iva])[val_t].to_numpy()

    full = TransferScorer(feature_cols=feature_cols).fit(
        x_eb.loc[tr], eb.loc[tr, "V"], eb.loc[tr, "A"], x_ps, ps["valence_ord"],
    )
    pred_te = full.predict(x_eb.loc[te])
    return {
        "emobank_test_V": spearman(pred_te[val_t], eb.loc[te, "V"]),
        "emobank_test_A": spearman(pred_te[aro_t], eb.loc[te, "A"]),
        "parlasent_oof_3": spearman(oof, ps["valence_ord"]),
        "parlasent_oof_6": spearman(oof[six], ps.loc[six, "valence_6"]),
    }


def main() -> None:
    """Train the NRC/CTX feature-transfer scorer on EmoBank + ParlaSent and save it."""
    from hparis.benchmarks import load_parlasent
    from hparis.emobank import load_emobank

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", choices=sorted(FEATURE_PRESETS), default="nolen58")
    p.add_argument("--out", type=Path, default=TRANSFER_MODEL_FILE)
    args = p.parse_args()

    cols = list(FEATURE_PRESETS[args.features])
    vad = load_nrc_vad()
    eb = load_emobank()
    ps = load_parlasent()
    x_eb = extract_nrc_ctx(eb["text"], vad=vad)
    x_ps = extract_nrc_ctx(ps["sentence"], vad=vad)

    metrics = evaluate_human_benchmarks(x_eb, eb, x_ps, ps, cols)
    print(f"Transfer ({args.features}, {len(cols)} cols):",
          {k: round(v, 4) for k, v in metrics.items()})

    tr = eb["split"].isin(["train", "dev"]).to_numpy()
    scorer = TransferScorer(feature_cols=cols).fit(
        x_eb.loc[tr], eb.loc[tr, "V"], eb.loc[tr, "A"], x_ps, ps["valence_ord"],
    )
    scorer.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
