# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Experiment script for N17: SemEval-2018 V-reg + EmoBank dev tuning."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline

from hparis import config
from hparis.benchmarks import load_parlasent
from hparis.emobank import load_emobank

SEMEVAL_DIR = config.ROOT / "data" / "external" / "semeval2018" / "SemEval2018-Task1-all-data" / "English" / "V-reg"


def load_semeval_vreg(directory: Path = SEMEVAL_DIR) -> pd.DataFrame:
    """Load English SemEval-2018 V-reg tweets (train + dev + test-gold)."""
    frames = [pd.read_csv(p, sep="\t") for p in sorted(directory.glob("*.txt"))]
    df = pd.concat(frames, ignore_index=True)
    return df[["Tweet", "Intensity Score"]].rename(columns={"Tweet": "text", "Intensity Score": "V_raw"}).dropna()


def _spearman(a, b) -> float:
    return float(spearmanr(a, b, nan_policy="omit").statistic)


def build_pipe(
    alpha: float = 3.0,
    sublinear_tf: bool = True,
    min_df_w: int = 2,
    min_df_c: int = 3,
    max_feat_w: int | None = None,
    max_feat_c: int | None = None,
    w_words: float = 1.0,
    w_chars: float = 1.0,
) -> Pipeline:
    """Build TF-IDF (words 1-2 + char_wb 3-5) + Ridge pipeline."""
    features = FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_w, max_features=max_feat_w,
                                      sublinear_tf=sublinear_tf, dtype=np.float32)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df_c,
                                      max_features=max_feat_c, sublinear_tf=sublinear_tf, dtype=np.float32)),
        ],
        transformer_weights={"words": w_words, "chars": w_chars},
    )
    return Pipeline([("tfidf", features), ("ridge", Ridge(alpha=alpha))])


def eval_valence_semeval(eb: pd.DataFrame, ps: pd.DataFrame, sv: pd.DataFrame) -> None:
    """Evaluate SemEval V-reg addition with weights 0, 0.25, 0.5, 1.0."""
    tr = eb[eb.split == "train"]
    dv = eb[eb.split == "dev"]
    te = eb[eb.split == "test"]
    tr_dv = pd.concat([tr, dv], ignore_index=True)

    print("=== PART 1: SemEval-2018 V-reg for Valence (alpha=3.0) ===")
    for weight in [0.0, 0.25, 0.5, 1.0]:
        for alpha in [3.0, 5.0]:
            # Fit on train (+ SemEval) -> eval on dev, test, ParlaSent
            if weight == 0.0:
                m_tr = build_pipe(alpha=alpha).fit(tr["text"], tr["V"].to_numpy())
                m_td = build_pipe(alpha=alpha).fit(tr_dv["text"], tr_dv["V"].to_numpy())
            else:
                v_sv_tr = ((sv["V_raw"] - sv["V_raw"].mean()) / sv["V_raw"].std()) * tr["V"].std() + tr["V"].mean()
                texts_tr = pd.concat([tr["text"], sv["text"]], ignore_index=True)
                y_tr = np.concatenate([tr["V"].to_numpy(), v_sv_tr.to_numpy()])
                sw_tr = np.concatenate([np.ones(len(tr)), np.full(len(sv), weight)])
                m_tr = build_pipe(alpha=alpha).fit(texts_tr, y_tr, ridge__sample_weight=sw_tr)

                v_sv_td = ((sv["V_raw"] - sv["V_raw"].mean()) / sv["V_raw"].std()) * tr_dv["V"].std() + tr_dv["V"].mean()
                texts_td = pd.concat([tr_dv["text"], sv["text"]], ignore_index=True)
                y_td = np.concatenate([tr_dv["V"].to_numpy(), v_sv_td.to_numpy()])
                sw_td = np.concatenate([np.ones(len(tr_dv)), np.full(len(sv), weight)])
                m_td = build_pipe(alpha=alpha).fit(texts_td, y_td, ridge__sample_weight=sw_td)

            dev_v = _spearman(dv["V"], m_tr.predict(dv["text"]))
            test_v = _spearman(te["V"], m_tr.predict(te["text"]))
            ps3_tr = _spearman(ps["valence_ord"], m_tr.predict(ps["sentence"]))
            ps6_tr = _spearman(ps["valence_6"], m_tr.predict(ps["sentence"]))
            ps3_td = _spearman(ps["valence_ord"], m_td.predict(ps["sentence"]))
            ps6_td = _spearman(ps["valence_6"], m_td.predict(ps["sentence"]))
            print(
                f"w={weight:.2f} alpha={alpha:4.1f} | dev_V={dev_v:.4f} test_V={test_v:.4f} "
                f"| PS3(tr)={ps3_tr:.4f} PS6(tr)={ps6_tr:.4f} | PS3(td)={ps3_td:.4f} PS6(td)={ps6_td:.4f}"
            )


def tune_on_dev(eb: pd.DataFrame) -> dict[str, dict]:
    """Grid-search TF-IDF + Ridge hyperparameters on EmoBank dev ONLY (per axis)."""
    tr = eb[eb.split == "train"]
    dv = eb[eb.split == "dev"]
    print("\n=== PART 2: Dev tuning per axis (EmoBank dev ONLY) ===")

    # Step 2a: alpha + sublinear_tf + min_df + weights
    configs = []
    for sublinear in [True, False]:
        for min_w, min_c in [(2, 3), (2, 5), (1, 2), (3, 5)]:
            for w_w, w_c in [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.5), (1.0, 0.5)]:
                configs.append((sublinear, min_w, min_c, None, None, w_w, w_c))
    # Also test max_features with default min_df/weights
    for max_w, max_c in [(20000, 40000), (40000, 80000), (60000, 100000)]:
        configs.append((True, 2, 3, max_w, max_c, 1.0, 1.0))

    alphas = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
    best = {"V": (-1.0, None), "A": (-1.0, None)}
    t0 = time.perf_counter()
    for sublinear, min_w, min_c, max_w, max_c, w_w, w_c in configs:
        # Fit vectorizer once per feature config, then sweep alphas fast
        feats = FeatureUnion(
            [
                ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=min_w, max_features=max_w,
                                          sublinear_tf=sublinear, dtype=np.float32)),
                ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_c,
                                          max_features=max_c, sublinear_tf=sublinear, dtype=np.float32)),
            ],
            transformer_weights={"words": w_w, "chars": w_c},
        )
        x_tr = feats.fit_transform(tr["text"])
        x_dv = feats.transform(dv["text"])
        for alpha in alphas:
            pred = Ridge(alpha=alpha).fit(x_tr, tr[["V", "A"]].to_numpy()).predict(x_dv)
            for idx, ax in enumerate(("V", "A")):
                rho = _spearman(dv[ax], pred[:, idx])
                if rho > best[ax][0]:
                    best[ax] = (rho, {
                        "alpha": alpha, "sublinear_tf": sublinear,
                        "min_df_w": min_w, "min_df_c": min_c,
                        "max_feat_w": max_w, "max_feat_c": max_c,
                        "w_words": w_w, "w_chars": w_c,
                    })
    print(f"Grid search done in {time.perf_counter() - t0:.1f}s")
    for ax in ("V", "A"):
        print(f"Best dev {ax}: {best[ax][0]:.4f} with {best[ax][1]}")
    return {ax: best[ax][1] for ax in ("V", "A")}


def evaluate_selected(eb: pd.DataFrame, ps: pd.DataFrame, best_cfg: dict[str, dict]) -> None:
    """Compare baseline vs dev-tuned per-axis configs on EmoBank test and ParlaSent."""
    tr = eb[eb.split == "train"]
    dv = eb[eb.split == "dev"]
    te = eb[eb.split == "test"]
    tr_dv = pd.concat([tr, dv], ignore_index=True)

    print("\n=== PART 3: Evaluation of dev-tuned configs ===")
    for label, cfg_v, cfg_a in [
        ("baseline (alpha=3.0)", {"alpha": 3.0}, {"alpha": 3.0}),
        ("tuned_per_axis", best_cfg["V"], best_cfg["A"]),
    ]:
        mv_tr = build_pipe(**cfg_v).fit(tr["text"], tr["V"].to_numpy())
        ma_tr = build_pipe(**cfg_a).fit(tr["text"], tr["A"].to_numpy())
        mv_td = build_pipe(**cfg_v).fit(tr_dv["text"], tr_dv["V"].to_numpy())

        dev_v = _spearman(dv["V"], mv_tr.predict(dv["text"]))
        dev_a = _spearman(dv["A"], ma_tr.predict(dv["text"]))
        test_v = _spearman(te["V"], mv_tr.predict(te["text"]))
        test_a = _spearman(te["A"], ma_tr.predict(te["text"]))
        ps3 = _spearman(ps["valence_ord"], mv_td.predict(ps["sentence"]))
        ps6 = _spearman(ps["valence_6"], mv_td.predict(ps["sentence"]))
        print(
            f"{label:22s} | dev V={dev_v:.4f} A={dev_a:.4f} | test V={test_v:.4f} A={test_a:.4f} "
            f"| PS3={ps3:.4f} PS6={ps6:.4f}"
        )


def main() -> None:
    """Run N17 experiments."""
    eb = load_emobank()
    ps = load_parlasent()
    sv = load_semeval_vreg()
    print(f"Loaded EmoBank={len(eb)}, ParlaSent={len(ps)}, SemEval V-reg={len(sv)}")
    eval_valence_semeval(eb, ps, sv)
    best_cfg = tune_on_dev(eb)
    evaluate_selected(eb, ps, best_cfg)


if __name__ == "__main__":
    main()
