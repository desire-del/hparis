# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Valence / arousal text model trained from scratch on EmoBank (public human annotations).

EmoBank (Buechel & Hahn, EACL 2017, github.com/JULIELab/EmoBank): ~10k English sentences
rated 1-5 on valence (V), arousal (A) and dominance. Public resource, allowed by the coaches.
No pretrained model: TF-IDF word and character n-grams + Ridge, fitted here.

It gives what the provided NRC columns cannot: a model that reads raw text, evaluated on
held-out human ratings (EmoBank official test split, Spearman = scale-free metric).
Limit: trained on English; French originals are out of domain (see `score`).

    python -m hparis.emobank train                       # tune on dev, report test, save
    python -m hparis.emobank score --name sample_x_test  # agreement with NRC per parliament
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline

from hparis import config

EMOBANK_FILE = config.ROOT / "data" / "external" / "emobank" / "emobank.csv"
MODEL_FILE = config.MODELS_DIR / "emobank_tfidf.joblib"
# EmoBank column -> contest target.
AXES = {"V": config.TARGETS[0], "A": config.TARGETS[1]}
ALPHAS = [0.3, 1.0, 3.0, 10.0]  # small grid, tuned on the official dev split only


def load_emobank(path=EMOBANK_FILE) -> pd.DataFrame:
    """EmoBank sentences with their split and ratings (the one empty text is dropped)."""
    df = pd.read_csv(path)
    return df.dropna(subset=["text"]).reset_index(drop=True)


def build_model(alpha: float = 1.0) -> Pipeline:
    """TF-IDF words (1-2) + characters (3-5, robust to spelling and morphology) -> Ridge."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  dtype=np.float32)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  sublinear_tf=True, dtype=np.float32)),
    ])
    return Pipeline([("tfidf", features), ("ridge", Ridge(alpha=alpha))])


def spearman_by_axis(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Spearman correlation per axis (columns ordered as AXES)."""
    return {
        axis: float(spearmanr(y_true[:, i], y_pred[:, i]).statistic)
        for i, axis in enumerate(AXES)
    }


def tune_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Pick alpha on dev (mean Spearman), report test once, refit on train+dev."""
    cols = list(AXES)
    parts = {s: df[df.split == s] for s in ("train", "dev", "test")}
    dev_scores = {}
    for alpha in ALPHAS:
        model = build_model(alpha).fit(parts["train"].text, parts["train"][cols].to_numpy())
        dev_scores[alpha] = spearman_by_axis(
            parts["dev"][cols].to_numpy(), model.predict(parts["dev"].text))
    best = max(ALPHAS, key=lambda a: np.mean(list(dev_scores[a].values())))

    start = time.perf_counter()
    model = build_model(best).fit(parts["train"].text, parts["train"][cols].to_numpy())
    fit_s = time.perf_counter() - start
    test = spearman_by_axis(parts["test"][cols].to_numpy(), model.predict(parts["test"].text))

    train_dev = pd.concat([parts["train"], parts["dev"]])
    final = build_model(best).fit(train_dev.text, train_dev[cols].to_numpy())
    report = {"alpha": best, "dev_spearman": dev_scores, "test_spearman": test,
              "fit_seconds_train": round(fit_s, 1), "n_train": len(parts["train"]),
              "n_test": len(parts["test"])}
    return final, report


def predict_targets(model: Pipeline, texts: pd.Series) -> pd.DataFrame:
    """Scores named after the contest targets (EmoBank 1-5 scale, not rescaled)."""
    pred = model.predict(texts.fillna("").astype(str))
    return pd.DataFrame(pred, columns=list(AXES.values()), index=texts.index)


def agreement_with_nrc(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Spearman between the EmoBank model and the provided NRC means, per parliament."""
    nrc = {config.TARGETS[0]: "nrc_V_mean", config.TARGETS[1]: "nrc_A_mean"}
    rows = []
    for source, idx in df.groupby("source").groups.items():
        row = {"source": source, "n": len(idx)}
        for target, col in nrc.items():
            row[f"rho_{col}"] = float(
                spearmanr(scores.loc[idx, target], df.loc[idx, col]).statistic)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: `train` (tune, evaluate, save) or `score` (apply to a contest dataset)."""
    from hparis.data import load

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sc = sub.add_parser("score")
    sc.add_argument("--name", default="sample_x_test")
    sc.add_argument("--nrows", type=int, default=None)
    args = p.parse_args()

    if args.cmd == "train":
        model, report = tune_and_evaluate(load_emobank())
        config.MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump({"model": model, "report": report}, MODEL_FILE)
        print(json.dumps(report, indent=2))
        print(f"saved -> {MODEL_FILE}")
        return

    model = joblib.load(MODEL_FILE)["model"]
    cols = [config.ID_COL, "source", config.TEXT_COL, "nrc_V_mean", "nrc_A_mean"]
    df = load(args.name, columns=cols, nrows=args.nrows)
    start = time.perf_counter()
    scores = predict_targets(model, df[config.TEXT_COL])
    print(f"scored {len(df)} speeches in {time.perf_counter() - start:.1f}s")
    print(agreement_with_nrc(df, scores).round(3).to_string(index=False))
    print(scores.groupby(df["source"].to_numpy()).agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
