# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Train and evaluate `MetaStack` on leakage-free OOF human components (EmoBank + ParlaSent EN).

Aligns OOF components with v6 inference (`emobank cw=1`, `transfer_sent cw=20`; `docs/V6_EXPERIMENTS.md`
V6_01/V6_02 gained +0.024 on EmoBank pseudo arousal). Groups folds by document ID so
pseudo-speeches never leak across train/val. Produces `models/meta_stack.joblib` for `ensemble_build`.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hparis import config, ensemble, transfer_fit
from hparis.arousal_lex import ArousalLexScorer
from hparis.benchmarks import load_parlasent, load_warriner, spearman
from hparis.emobank import MODEL_FILE as EMO_FILE
from hparis.emobank import build_model, load_emobank
from hparis.features_extra import (
    add_interaction_features,
    build_emobank_pseudo,
    build_parlasent_pseudo,
)
from hparis.features_repro import _split_lexicon, load_nrc_vad
from hparis.hansard_lex import HansardLexScorer
from hparis.intensity import IntensityScorer
from hparis.lexicon import AXES, NRCShrinkage, nrc_hits
from hparis.meta import ARO, DEFAULT_COMPONENTS, META_MODEL_FILE, VAL, MetaStack
from hparis.transfer import TRANSFER_MODEL_FILE, TransferScorer
from hparis.transfer_sent import extract_transfer_v2_fast
from hparis.vader import VaderScorer


def _chunked_score(texts: pd.Series, kind: str, model, chunk_words: int = 50) -> pd.DataFrame:
    """Compute chunked `emobank`, `warriner` or sentence-level `vader` component frames."""
    chunks = ensemble.chunk_texts(texts, 1 if kind == "vader" else chunk_words)
    if kind == "emobank":
        pred = np.asarray(model.predict(chunks["text"]))
        cols = {t: ensemble.weighted_by_doc(chunks, pred[:, i], chunks["n_words"]) for i, t in enumerate(config.TARGETS)}
    elif kind == "warriner":
        s = model.score(chunks["text"])
        w = chunks["n_words"] * (s["coverage"] > 0)
        cols = {t: ensemble.weighted_by_doc(chunks, s[a], w) for t, a in ensemble.AXIS_NAMES.items()}
    else:
        s = model.score_sentences(chunks["text"])
        cols = {t: ensemble.weighted_by_doc(chunks, s[a], chunks["n_words"]) for t, a in ensemble.AXIS_NAMES.items()}
    return pd.DataFrame(cols).reindex(texts.index)


def _score_transfer_sent(chunks: pd.DataFrame, c_feats: pd.DataFrame, scorer: TransferScorer, idx: pd.Index) -> pd.DataFrame:
    """Predict chunk-level `transfer_sent` using training scalers and word-weighted doc mean."""
    orig = scorer.target_scalers
    scorer.target_scalers = None
    try:
        pred = scorer.predict(c_feats)
    finally:
        scorer.target_scalers = orig
    return pd.DataFrame({t: ensemble.weighted_by_doc(chunks, pred[t], chunks["n_words"]) for t in config.TARGETS}).reindex(idx)


def _nrc_and_peak(x_feat: pd.DataFrame, nrc: NRCShrinkage, mu_s: float, k_s: float) -> tuple[pd.DataFrame, pd.Series]:
    """Compute shrunk NRC mean and debiased arousal peak from reproduced `nrc_*` features."""
    mean_col, std_col = AXES[ARO]
    hits = nrc_hits(x_feat)
    s_unb = ensemble._unbias_nrc_std(x_feat[std_col].to_numpy(float), hits, mu_s)
    w = np.maximum(hits - 1.0, 0.0)
    shrunk = (w * s_unb + k_s * mu_s) / (w + k_s) if k_s > 0.0 else s_unb
    return nrc.predict(x_feat), pd.Series(x_feat[mean_col].to_numpy(float) + ensemble.NRC_PEAK_Z * shrunk, index=x_feat.index)


def _assign_folds(frame: pd.DataFrame, y_col: str, groups: pd.Series) -> pd.DataFrame:
    """Assign document-grouped K-fold indices to prevent sentence-to-pseudo-speech leakage."""
    folds = np.zeros(len(frame), dtype=int)
    for k, (_, iva) in enumerate(GroupKFold(n_splits=config.N_FOLDS).split(frame, frame[y_col], groups)):
        folds[iva] = k
    return frame.assign(fold=folds)


def build_human_oof_dataset(seed: int = config.SEED, emobank_chunk_words: int = 1, transfer_sent_chunk_words: int | None = 20) -> dict[str, dict]:
    """Compute leakage-free 5-fold grouped OOF ensemble components on EmoBank and ParlaSent."""
    vad, warriner, vader = load_nrc_vad(), load_warriner(), VaderScorer()
    uni, mwe, max_n = _split_lexicon(vad)
    emo_full, tr_full = joblib.load(EMO_FILE)["model"], TransferScorer.load(TRANSFER_MODEL_FILE)
    eb = load_emobank()
    eb["doc"] = eb["id"].astype(str).str.rsplit("_", n=2, expand=True)[0]
    m_tr = eb["split"].isin(["train", "dev"])
    eb_tr = _assign_folds(eb[m_tr].reset_index(drop=True), "V", eb.loc[m_tr, "doc"].reset_index(drop=True))
    eb_te = eb[eb["split"] == "test"].reset_index(drop=True)
    ps = load_parlasent().reset_index(drop=True)
    ps = _assign_folds(ps.assign(val_target=transfer_fit._parlasent_merged_target(ps)), "valence_ord", ps["document_id"].astype(str))
    eb_tr_p = pd.concat([build_emobank_pseudo(eb_tr[eb_tr["fold"] == k], seed=seed + k).assign(fold=k) for k in range(config.N_FOLDS)], ignore_index=True)
    ps_p = pd.concat([build_parlasent_pseudo(ps[ps["fold"] == k], n_speeches=300, seed=seed + k).assign(fold=k) for k in range(config.N_FOLDS)], ignore_index=True)
    eb_te_p = build_emobank_pseudo(eb_te, seed=seed + 100)
    specs = {
        "eb_tr_s": (eb_tr["text"], eb_tr[["V", "A", "fold"]].copy()), "eb_tr_p": (eb_tr_p["text"], eb_tr_p[["V", "A", "fold"]].copy()),
        "eb_te_s": (eb_te["text"], eb_te[["V", "A"]].copy()), "eb_te_p": (eb_te_p["text"], eb_te_p[["V", "A"]].copy()),
        "ps_s": (ps["sentence"], ps[["valence_ord", "valence_6", "val_target", "fold"]].copy()), "ps_p": (ps_p["sentence"], ps_p[["val_target", "fold"]].copy()),
    }
    feats = {n: transfer_fit.extract_transfer_features(t, vad) for n, (t, _) in specs.items()}
    s_ch = {n: ensemble.chunk_texts(t, transfer_sent_chunk_words) for n, (t, _) in specs.items()} if transfer_sent_chunk_words is not None else {}
    s_ft = {n: add_interaction_features(extract_transfer_v2_fast(c["text"], uni, mwe, max_n)) for n, c in s_ch.items()}
    sig_war = ensemble._within_speech_std(warriner, eb_tr["text"])
    nrc_full, (mu_full, k_full) = NRCShrinkage().fit(feats["eb_tr_s"]), ensemble._fit_nrc_std_eb(feats["eb_tr_s"])
    int_full = IntensityScorer().fit(eb_tr["text"], eb_tr["A"])
    aro_lex = ArousalLexScorer()
    hansard_lex = HansardLexScorer()

    comps: dict[str, dict[str, pd.DataFrame]] = {}
    for name, (texts, _) in specs.items():
        empty = pd.DataFrame(np.nan, index=texts.index, columns=config.TARGETS)
        is_te = name in ("eb_te_s", "eb_te_p")
        int_df = empty.copy()
        if is_te:
            int_df[ARO] = int_full.predict_texts(texts)
        lex_sc = aro_lex.score(texts) if name.startswith("eb_") else pd.DataFrame(index=texts.index)
        comps[name] = {
            "warriner": _chunked_score(texts, "warriner", warriner), "vader": _chunked_score(texts, "vader", vader),
            "lex_peak": empty.assign(**{ARO: ensemble.lexicon_peak(warriner, texts, top_k=ensemble.PEAK_TOP_K, within_std=sig_war)}),
            "nrc": empty.copy(), "nrc_peak": empty.copy(), "intensity": int_df,
            "glasgow": empty.assign(**{ARO: lex_sc["glasgow"]}) if "glasgow" in lex_sc else empty.copy(),
            "nrc_ail": empty.assign(**{ARO: lex_sc["nrc_ail"]}) if "nrc_ail" in lex_sc else empty.copy(),
            "hansard": empty.assign(**{VAL: hansard_lex.score(texts)}),
            "emobank": _chunked_score(texts, "emobank", emo_full, emobank_chunk_words) if name in ("eb_te_s", "eb_te_p", "ps_s", "ps_p") else empty.copy(),
            "transfer": tr_full.predict(feats[name]) if is_te else empty.copy(),
            "transfer_sent": _score_transfer_sent(s_ch[name], s_ft[name], tr_full, texts.index) if (is_te and s_ch) else empty.copy(),
        }
        if is_te:
            comps[name]["nrc"], comps[name]["nrc_peak"][ARO] = _nrc_and_peak(feats[name], nrc_full, mu_full, k_full)

    for k in range(config.N_FOLDS):
        eb_in, ps_in = (eb_tr["fold"] != k).to_numpy(), (ps["fold"] != k).to_numpy()
        nrc_k, (mu_k, ks_k) = NRCShrinkage().fit(feats["eb_tr_s"].loc[eb_in]), ensemble._fit_nrc_std_eb(feats["eb_tr_s"].loc[eb_in])
        emo_k = build_model(alpha=3.0).fit(eb_tr.loc[eb_in, "text"], eb_tr.loc[eb_in, ["V", "A"]].to_numpy())
        int_k = IntensityScorer().fit(eb_tr.loc[eb_in, "text"], eb_tr.loc[eb_in, "A"])
        tr_k = transfer_fit.fit_transfer_multiscale(TransferScorer(), eb_tr.loc[eb_in], feats["eb_tr_s"].loc[eb_in], ps.loc[ps_in], feats["ps_s"].loc[ps_in], vad, use_pseudo=True, n_ps_pseudo=1200)
        for name in ("eb_tr_s", "eb_tr_p", "ps_s", "ps_p"):
            texts, meta = specs[name]
            idx = texts.index[(meta["fold"] == k).to_numpy()]
            comps[name]["nrc"].loc[idx], comps[name]["nrc_peak"].loc[idx, ARO] = _nrc_and_peak(feats[name].loc[idx], nrc_k, mu_k, ks_k)
            comps[name]["transfer"].loc[idx] = tr_k.predict(feats[name].loc[idx])
            if s_ch:
                sub_ch = s_ch[name][s_ch[name]["doc"].isin(idx)]
                comps[name]["transfer_sent"].loc[idx] = _score_transfer_sent(sub_ch, s_ft[name].loc[sub_ch.index], tr_k, idx)
            if name.startswith("eb_tr"):
                comps[name]["emobank"].loc[idx] = _chunked_score(texts.loc[idx], "emobank", emo_k, emobank_chunk_words)
                comps[name]["intensity"].loc[idx, ARO] = int_k.predict_texts(texts.loc[idx])
    return {name: {"comps": comps[name], "meta": meta} for name, (_, meta) in specs.items()}


def _std_frame(
    comps: dict[str, pd.DataFrame], cols: tuple[str, ...], target: str,
    stats: dict[str, tuple[float, float]] | None = None, transfer_col: str = "transfer_sent",
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    fitted = {} if stats is None else stats
    data = {}
    for c in cols:
        s = comps[transfer_col if (c == "transfer" and transfer_col in comps) else c][target].to_numpy(float)
        if stats is None:
            mu, sd = float(np.nanmean(s)), float(np.nanstd(s))
            fitted[c] = (mu, sd if np.isfinite(sd) and sd > 1e-12 else 1.0)
        mu, sd = fitted[c]
        z = (s - mu) / sd
        data[c] = np.where(np.isfinite(z), z, 0.0)
    return pd.DataFrame(data), fitted


def _assemble_training(
    bundle: dict[str, dict], use_pseudo: bool = True, exclude_fold: int | None = None,
    transfer_col: str = "transfer_sent",
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    x_by_t, y_by_t, sw_by_t, block_stats = {}, {}, {}, {VAL: {}, ARO: {}}
    specs = {
        VAL: [("eb_tr_s", "V", 1.0), ("ps_s", "val_target", 2.0)] + ([("eb_tr_p", "V", 3.0), ("ps_p", "val_target", 3.0)] if use_pseudo else []),
        ARO: [("eb_tr_s", "A", 1.0)] + ([("eb_tr_p", "A", 3.0)] if use_pseudo else []),
    }
    for target, entries in specs.items():
        cols = DEFAULT_COMPONENTS["en"][target]
        xs, ys, sws = [], [], []
        for name, y_col, wt in entries:
            meta = bundle[name]["meta"]
            mask = np.ones(len(meta), bool) if exclude_fold is None else (meta["fold"].to_numpy() != exclude_fold)
            xb, st = _std_frame({c: v.loc[mask] for c, v in bundle[name]["comps"].items()}, cols, target, transfer_col=transfer_col)
            y_raw = meta.loc[mask, y_col].to_numpy(float)
            sd = float(np.std(y_raw))
            block_stats[target][name] = st
            xs.append(xb)
            ys.append((y_raw - float(np.mean(y_raw))) / (sd if sd > 1e-12 else 1.0))
            sws.append(np.full(len(y_raw), wt, dtype=float))
        x_by_t[target], y_by_t[target], sw_by_t[target] = pd.concat(xs, ignore_index=True), np.concatenate(ys), np.concatenate(sws)
    return x_by_t, y_by_t, sw_by_t, block_stats


def _fit_fold_meta(bundle: dict[str, dict], make_meta, use_pseudo: bool, exclude_fold: int | None, en_tc: str):
    x_en, y, sw, bst_en = _assemble_training(bundle, use_pseudo, exclude_fold, en_tc)
    x_fr, _, _, bst_fr = _assemble_training(bundle, use_pseudo, exclude_fold, "transfer")
    return make_meta().fit(x_en, y, sw, x_by_lang={"fr": x_fr}), {"en": bst_en, "fr": bst_fr}


def evaluate_meta(bundle: dict[str, dict], make_meta, use_pseudo: bool = True, en_transfer_col: str = "transfer_sent") -> pd.DataFrame:
    """Compare equal-weight baseline vs `MetaStack` on grouped OOF and untouched EmoBank test."""
    fold_fits = [_fit_fold_meta(bundle, make_meta, use_pseudo, k, en_transfer_col) for k in range(config.N_FOLDS)]
    full, bst_full = _fit_fold_meta(bundle, make_meta, use_pseudo, None, en_transfer_col)
    rows = []
    for lang, tc in (("en", en_transfer_col), ("fr", "transfer")):
        for target, axis in ((VAL, "V"), (ARO, "A")):
            cols, lcols = DEFAULT_COMPONENTS["en"][target], list(DEFAULT_COMPONENTS[lang][target])
            oof_m = {n: np.zeros(len(bundle[n]["meta"])) for n in ("eb_tr_s", "eb_tr_p", "ps_s", "ps_p")}
            oof_e = {n: np.zeros(len(bundle[n]["meta"])) for n in ("eb_tr_s", "eb_tr_p", "ps_s", "ps_p")}
            for k, (meta_k, bst_k) in enumerate(fold_fits):
                for name in ("eb_tr_s", "eb_tr_p", "ps_s", "ps_p"):
                    if target == ARO and name.startswith("ps"):
                        continue
                    mask = (bundle[name]["meta"]["fold"] == k).to_numpy()
                    ref = name if name in bst_k[lang][target] else ("eb_tr_s" if name.startswith("eb") else "ps_s")
                    x_va, _ = _std_frame({c: v.loc[mask] for c, v in bundle[name]["comps"].items()}, cols, target, bst_k[lang][target][ref], tc)
                    oof_m[name][mask], oof_e[name][mask] = meta_k._predict_block(x_va, lang, target), x_va[lcols].mean(axis=1).to_numpy()
            bst_t = bst_full[lang][target]
            x_ts, _ = _std_frame(bundle["eb_te_s"]["comps"], cols, target, bst_t["eb_tr_s"], tc)
            x_tp, _ = _std_frame(bundle["eb_te_p"]["comps"], cols, target, bst_t.get("eb_tr_p", bst_t["eb_tr_s"]), tc)
            for label, ps_pred, pp_pred, od in (("equal", x_ts[lcols].mean(axis=1), x_tp[lcols].mean(axis=1), oof_e),
                                                ("meta", full._predict_block(x_ts, lang, target), full._predict_block(x_tp, lang, target), oof_m)):
                row = {"lang": lang, "axis": axis, "model": label,
                       "eb_oof_s": spearman(od["eb_tr_s"], bundle["eb_tr_s"]["meta"][axis]),
                       "eb_oof_p": spearman(od["eb_tr_p"], bundle["eb_tr_p"]["meta"][axis]),
                       "eb_te_s": spearman(ps_pred, bundle["eb_te_s"]["meta"][axis]),
                       "eb_te_p": spearman(pp_pred, bundle["eb_te_p"]["meta"][axis])}
                if target == VAL:
                    pm = bundle["ps_s"]["meta"]
                    six = pm["valence_6"].notna().to_numpy()
                    row.update(ps3=spearman(od["ps_s"], pm["valence_ord"]), ps6=spearman(od["ps_s"][six], pm.loc[six, "valence_6"]), ps_p=spearman(od["ps_p"], bundle["ps_p"]["meta"]["val_target"]))
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Build OOF human components, evaluate equal vs MetaStack, fit final stack and save."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a, kw in (
        ("--mode", {"choices": ("simplex_ridge", "simplex_ccc", "nonneg_ridge", "lgb"), "default": "simplex_ridge"}),
        ("--shrink", {"type": float, "default": 0.05}), ("--alpha", {"type": float, "default": 100.0}),
        ("--fan-weight", {"type": float, "default": 0.0}), ("--emo-chunk-words", {"type": int, "default": 1}),
        ("--transfer-sent-chunk-words", {"type": int, "default": 20}), ("--no-pseudo", {"action": "store_true"}),
        ("--hansard-lex", {"action": "store_true", "help": "add the Hansard polarity component to English valence"}),
        ("--skip-eval", {"action": "store_true"}), ("--out", {"type": Path, "default": META_MODEL_FILE}),
    ):
        p.add_argument(a, **kw)
    args = p.parse_args()
    if args.hansard_lex and "hansard" not in DEFAULT_COMPONENTS["en"][VAL]:
        # Optional component (N26): not in the v6 default, see docs/HANSARD_LEX.md.
        DEFAULT_COMPONENTS["en"][VAL] += ("hansard",)
    t0, use_pseudo = time.perf_counter(), not args.no_pseudo
    bundle = build_human_oof_dataset(emobank_chunk_words=args.emo_chunk_words, transfer_sent_chunk_words=args.transfer_sent_chunk_words)
    make = lambda: MetaStack(mode=args.mode, shrink=args.shrink, alpha=args.alpha, fan_weight=args.fan_weight)
    if not args.skip_eval:
        print(evaluate_meta(bundle, make, use_pseudo=use_pseudo).round(4).to_string(index=False))
    meta, _ = _fit_fold_meta(bundle, make, use_pseudo, None, "transfer_sent")
    meta.save(args.out)
    print(meta.summary())
    print(f"saved -> {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
