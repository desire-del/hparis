# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Train and evaluate the feature-transfer scorer on EmoBank + ParlaSent EN.

Kept apart from `transfer.py` so pickled objects resolve to `hparis.transfer.TransferScorer`.
Evaluates on EmoBank held-out test and 5-fold document-grouped ParlaSent OOF
(`docs/TRANSFER_EXPERIMENTS.md`), then saves `models/transfer.joblib` for `ensemble_build`.

    python -m hparis.transfer_fit                         # default hybrid + pseudo-speeches
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hparis import config
from hparis.benchmarks import load_parlasent, spearman
from hparis.emobank import load_emobank
from hparis.features_extra import (
    build_emobank_pseudo,
    build_parlasent_pseudo,
    extract_en_cues,
)
from hparis.features_repro import DEFAULT_NRC_VERSION, NRC_VAD_FILES, extract_nrc_ctx, load_nrc_vad
from hparis.transfer import (
    DEFAULT_FEATURE_PRESET,
    FEATURE_PRESETS,
    TRANSFER_MODEL_FILE,
    TransferScorer,
)


def extract_transfer_features(texts: pd.Series, vad: dict) -> pd.DataFrame:
    """Extract NRC/CTX and Family G `en_*` features for raw English texts."""
    return pd.concat([extract_nrc_ctx(texts, vad=vad), extract_en_cues(texts)], axis=1)


def _parlasent_merged_target(ps: pd.DataFrame) -> np.ndarray:
    """Use 6-level reconciliation where available, else map 3-level {0,1,2} -> {0.5,2.5,4.5}."""
    ord3 = ps["valence_ord"].to_numpy(dtype=float)
    v6 = ps["valence_6"].to_numpy(dtype=float) if "valence_6" in ps.columns else np.full(len(ps), np.nan)
    return np.where(np.isfinite(v6), v6, ord3 * 2.0 + 0.5)


def fit_transfer_multiscale(
    scorer: TransferScorer,
    eb_tr: pd.DataFrame,
    x_eb_tr: pd.DataFrame,
    ps_tr: pd.DataFrame,
    x_ps_tr: pd.DataFrame,
    vad: dict,
    use_pseudo: bool = True,
    pseudo_weight: float = 1.0,
    n_ps_pseudo: int = 1500,
) -> TransferScorer:
    """Fit `scorer` on sentences plus optional multi-scale word-weighted pseudo-speeches."""
    y_ps_s = _parlasent_merged_target(ps_tr)
    if not use_pseudo:
        return scorer.fit(x_eb_tr, eb_tr["V"], eb_tr["A"], x_ps_tr, y_ps_s)

    peb = build_emobank_pseudo(eb_tr, seed=scorer.seed)
    x_peb = extract_transfer_features(peb["text"], vad)
    pps = build_parlasent_pseudo(ps_tr, n_speeches=n_ps_pseudo, seed=scorer.seed)
    x_pps = extract_transfer_features(pps["sentence"], vad)

    x_eb_all = pd.concat([x_eb_tr, x_peb], ignore_index=True)
    yv_eb_all = np.concatenate([eb_tr["V"].to_numpy(float), peb["V"].to_numpy(float)])
    ya_eb_all = np.concatenate([eb_tr["A"].to_numpy(float), peb["A"].to_numpy(float)])
    sw_eb = np.concatenate([np.ones(len(eb_tr)), np.full(len(peb), pseudo_weight)])

    x_ps_all = pd.concat([x_ps_tr, x_pps], ignore_index=True)
    yv_ps_all = np.concatenate([y_ps_s, pps["val_target"].to_numpy(float)])
    sw_ps = np.concatenate([np.full(len(ps_tr), scorer.parlasent_weight), np.full(len(pps), pseudo_weight)])
    return scorer.fit(x_eb_all, yv_eb_all, ya_eb_all, x_ps_all, yv_ps_all, sw_eb, sw_ps)


def evaluate_human_benchmarks(
    eb: pd.DataFrame, x_eb: pd.DataFrame, ps: pd.DataFrame, x_ps: pd.DataFrame,
    vad: dict, make_scorer, use_pseudo: bool = True,
) -> dict[str, float]:
    """Evaluate EmoBank held-out test (V, A) and 5-fold grouped ParlaSent OOF (3 & 6 levels)."""
    tr = eb["split"].isin(["train", "dev"]).to_numpy()
    te = (eb["split"] == "test").to_numpy()
    six = ps["valence_6"].notna().to_numpy()
    val_t, aro_t = config.TARGETS

    gkf = GroupKFold(n_splits=config.N_FOLDS)
    oof = np.zeros(len(ps), dtype=float)
    for itr, iva in gkf.split(x_ps, ps["valence_ord"], ps["document_id"].astype(str)):
        fm = fit_transfer_multiscale(
            make_scorer(), eb.loc[tr], x_eb.loc[tr], ps.iloc[itr], x_ps.iloc[itr],
            vad, use_pseudo=use_pseudo, n_ps_pseudo=1200,
        )
        oof[iva] = fm.predict(x_ps.iloc[iva])[val_t].to_numpy()

    full = fit_transfer_multiscale(
        make_scorer(), eb.loc[tr], x_eb.loc[tr], ps, x_ps, vad, use_pseudo=use_pseudo,
    )
    pred_te = full.predict(x_eb.loc[te])
    return {
        "emobank_test_V": spearman(pred_te[val_t], eb.loc[te, "V"]),
        "emobank_test_A": spearman(pred_te[aro_t], eb.loc[te, "A"]),
        "parlasent_oof_3": spearman(oof, ps["valence_ord"]),
        "parlasent_oof_6": spearman(oof[six], ps.loc[six, "valence_6"]),
    }


def main() -> None:
    """Train the feature-transfer scorer on EmoBank + ParlaSent and save it."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", choices=sorted(FEATURE_PRESETS), default=DEFAULT_FEATURE_PRESET)
    p.add_argument("--lexicon", choices=sorted(NRC_VAD_FILES), default=DEFAULT_NRC_VERSION)
    p.add_argument("--mode", choices=("hybrid", "ridge"), default="hybrid")
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--out", type=Path, default=TRANSFER_MODEL_FILE)
    args = p.parse_args()

    cols = list(FEATURE_PRESETS[args.features])
    vad = load_nrc_vad(version=args.lexicon)
    eb, ps = load_emobank(), load_parlasent()
    x_eb = extract_transfer_features(eb["text"], vad)
    x_ps = extract_transfer_features(ps["sentence"], vad)

    def _make() -> TransferScorer:
        if args.mode == "ridge":
            return TransferScorer(
                feature_cols=cols, lexicon_version=args.lexicon,
                val_mode="ridge", aro_mode="ridge", val_align="z", aro_align="z",
                use_interactions=False,
            )
        return TransferScorer(feature_cols=cols, lexicon_version=args.lexicon)

    use_pseudo = not args.no_pseudo
    if not args.skip_eval:
        metrics = evaluate_human_benchmarks(eb, x_eb, ps, x_ps, vad, _make, use_pseudo=use_pseudo)
        print(f"Transfer ({args.mode}, {args.lexicon}, {args.features}):",
              {k: round(v, 4) for k, v in metrics.items()})

    tr = eb["split"].isin(["train", "dev"]).to_numpy()
    scorer = fit_transfer_multiscale(_make(), eb.loc[tr], x_eb.loc[tr], ps, x_ps, vad, use_pseudo=use_pseudo)
    scorer.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
