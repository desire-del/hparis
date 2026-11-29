# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Valence / arousal text model trained from scratch on EmoBank + SemEval-2018 V-reg.

EmoBank (Buechel & Hahn, EACL 2017): ~10k English sentences rated 1-5 on V and A.
SemEval-2018 Task 1 V-reg English (Mohammad et al., 2018): 2,567 tweets rated [0, 1] on
valence, standardized onto EmoBank's V scale and used for valence only (`docs/TEXT_MODEL.md`,
`docs/AROUSAL_RESOURCES.md`: EI-reg rejected for arousal). No pretrained model: per-axis
TF-IDF (words 1-2 + chars 3-5) + Ridge tuned on EmoBank `dev`.

Saved to `models/emobank_tfidf.joblib`, loaded by `ensemble_build.py`, scored at sentence
level (`chunk_words=1`) by `EnsembleScorer` (`ensemble.py`) and `meta_fit.py`; also provides
`human_output_scale` so ensemble outputs stay anchored on human ratings (`docs/METHOD_V6.md`).

    python -m hparis.emobank train                       # tune on dev, report test, save
    python -m hparis.emobank score --name sample_x_test  # agreement with NRC per parliament
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from hparis import config

EMOBANK_FILE = config.ROOT / "data" / "external" / "emobank" / "emobank.csv"
SEMEVAL_VREG_DIR = config.ROOT / "data" / "external" / "semeval2018" / "SemEval2018-Task1-all-data" / "English" / "V-reg"
MODEL_FILE = config.MODELS_DIR / "emobank_tfidf.joblib"
AXES = {"V": config.TARGETS[0], "A": config.TARGETS[1]}
ALPHAS = [0.3, 1.0, 2.0, 3.0, 5.0, 10.0]
DEFAULT_V_PARAMS = {"sublinear_tf": True, "min_df_w": 1, "min_df_c": 2}
DEFAULT_A_PARAMS = {"sublinear_tf": False, "min_df_w": 1, "min_df_c": 2}

PUNCT_TOKEN_RE = re.compile(r"\.{2,}|…|!{2,}|!|\?|\b\w\w+\b")
ELLIPSIS_RE = re.compile(r"\.{2,}|…")
WORD_RE = re.compile(r"\b\w\w+\b")
PUNCT_REPEAT_RE = re.compile(r"[!?]{2,}")


def punct_tokenize(text: str) -> list[str]:
    """Tokenize text while keeping expressive punctuation and an all-caps marker."""
    tokens: list[str] = []
    for match in PUNCT_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok == "…" or tok.startswith("."):
            tokens.append("...")
        elif tok.startswith("!"):
            tokens.append("!!" if len(tok) >= 2 else "!")
        elif tok == "?":
            tokens.append("?")
        else:
            tokens.append(tok.lower())
            if sum(c.isalpha() for c in tok) >= 2 and tok.isupper():
                tokens.append("__ALLCAPS__")
    return tokens


def _extract_punct_row(text: str) -> tuple[float, float, float, float, float]:
    """Return (n_excl, n_quest, n_ellipsis, allcaps_share, has_punct_repeat) for one text."""
    n_excl = float(text.count("!"))
    n_quest = float(text.count("?"))
    n_ellipsis = float(len(ELLIPSIS_RE.findall(text)))
    words = WORD_RE.findall(text)
    if words:
        n_caps = sum(1 for w in words if sum(c.isalpha() for c in w) >= 2 and w.isupper())
        allcaps_share = n_caps / len(words)
    else:
        allcaps_share = 0.0
    has_repeat = 1.0 if PUNCT_REPEAT_RE.search(text) is not None else 0.0
    return (n_excl, n_quest, n_ellipsis, allcaps_share, has_repeat)


class PunctuationFeatures(BaseEstimator, TransformerMixin):
    """Extract 5 expressive punctuation and capitalization features per sentence."""

    def fit(self, X, y=None):
        """Stateless transformer; returns self."""
        return self

    def transform(self, X) -> np.ndarray:
        """Return float32 array of shape `(n_samples, 5)`."""
        rows = [_extract_punct_row("" if t is None else str(t)) for t in X]
        if not rows:
            return np.zeros((0, 5), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)


def load_emobank(path=EMOBANK_FILE) -> pd.DataFrame:
    """EmoBank sentences with their split and ratings (the one empty text is dropped)."""
    df = pd.read_csv(path)
    return df.dropna(subset=["text"]).reset_index(drop=True)


def load_semeval_vreg(directory: Path = SEMEVAL_VREG_DIR) -> pd.DataFrame:
    """Load English SemEval-2018 Task 1 V-reg tweets (train + dev + test-gold)."""
    files = sorted(Path(directory).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No SemEval V-reg files found in {directory}")
    df = pd.concat([pd.read_csv(p, sep="\t") for p in files], ignore_index=True)
    return df[["Tweet", "Intensity Score"]].rename(columns={"Tweet": "text", "Intensity Score": "V_raw"}).dropna()


def rescale_to_emobank(values: pd.Series | np.ndarray, ref: pd.Series | np.ndarray) -> np.ndarray:
    """Standardize `values` and map them to the mean and std of `ref`."""
    arr = np.asarray(values, dtype=float)
    ref_arr = np.asarray(ref, dtype=float)
    std = float(arr.std())
    if std <= 1e-12:
        return np.full_like(arr, float(ref_arr.mean()))
    return ((arr - float(arr.mean())) / std) * float(ref_arr.std()) + float(ref_arr.mean())


def human_output_scale(path=EMOBANK_FILE) -> dict[str, tuple[float, float]]:
    """Mean and std of EmoBank human ratings rescaled from 1-5 to [0, 1], per target.

    Output scale derives strictly from human ratings (no information from the contest targets).
    """
    df = load_emobank(path)
    return {target: (float(((df[axis] - 1.0) / 4.0).mean()), float(((df[axis] - 1.0) / 4.0).std()))
            for axis, target in AXES.items()}


def build_model(
    alpha: float = 3.0, *, sublinear_tf: bool = True, min_df_w: int = 2, min_df_c: int = 3,
    max_features_w: int | None = None, max_features_c: int | None = None,
    w_words: float = 1.0, w_chars: float = 1.0, punctuation: bool = False,
) -> Pipeline:
    """TF-IDF words (1-2) + characters (3-5) -> Ridge (backward-compatible signature)."""
    word_kwargs = (
        {"tokenizer": punct_tokenize, "token_pattern": None, "lowercase": False}
        if punctuation
        else {}
    )
    transformers: list[tuple[str, object]] = [
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_w, max_features=max_features_w,
                                  sublinear_tf=sublinear_tf, dtype=np.float32, **word_kwargs)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df_c,
                                  max_features=max_features_c, sublinear_tf=sublinear_tf, dtype=np.float32)),
    ]
    if punctuation:
        transformers.append(
            ("punct", Pipeline([("extract", PunctuationFeatures()), ("scale", StandardScaler())]))
        )
    features = FeatureUnion(
        transformers,
        transformer_weights={"words": w_words, "chars": w_chars},
    )
    return Pipeline([("tfidf", features), ("ridge", Ridge(alpha=alpha))])


class DualAxisTextModel:
    """Per-axis TF-IDF + Ridge wrapper exposing `.fit(texts, y)` and `.predict(texts) -> (n, 2)`."""

    def __init__(self, v_model: Pipeline, a_model: Pipeline):
        self.v_model = v_model
        self.a_model = a_model

    def fit(
        self, texts, y: np.ndarray, *, v_texts=None,
        v_targets: np.ndarray | None = None, v_sample_weight: np.ndarray | None = None,
    ) -> DualAxisTextModel:
        """Fit valence and arousal pipelines (optionally with extra valence data)."""
        y_arr = np.asarray(y, dtype=float)
        vt = texts if v_texts is None else v_texts
        vy = y_arr[:, 0] if v_targets is None else np.asarray(v_targets, dtype=float)
        if v_sample_weight is not None:
            self.v_model.fit(vt, vy, ridge__sample_weight=v_sample_weight)
        else:
            self.v_model.fit(vt, vy)
        self.a_model.fit(texts, y_arr[:, 1])
        return self

    def predict(self, texts) -> np.ndarray:
        """Predict `[V, A]` array of shape `(n_samples, 2)`."""
        return np.column_stack([self.v_model.predict(texts), self.a_model.predict(texts)])


def spearman_by_axis(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Spearman correlation per axis (columns ordered as AXES)."""
    return {axis: float(spearmanr(y_true[:, i], y_pred[:, i]).statistic) for i, axis in enumerate(AXES)}


def pearson_by_axis(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pearson correlation per axis (columns ordered as AXES)."""
    return {axis: float(pearsonr(y_true[:, i], y_pred[:, i]).statistic) for i, axis in enumerate(AXES)}


def _fit_dual(
    eb_df: pd.DataFrame, alpha_v: float, alpha_a: float, v_params: dict, a_params: dict,
    semeval_df: pd.DataFrame | None, semeval_weight: float, punctuation: bool = False,
) -> DualAxisTextModel:
    """Fit a `DualAxisTextModel` on `eb_df` (+ optional rescaled SemEval V-reg for valence)."""
    v_pipe = build_model(alpha=alpha_v, punctuation=punctuation, **v_params)
    a_pipe = build_model(alpha=alpha_a, punctuation=punctuation, **a_params)
    model = DualAxisTextModel(v_pipe, a_pipe)
    if semeval_df is None or len(semeval_df) == 0 or semeval_weight <= 0.0:
        return model.fit(eb_df["text"], eb_df[["V", "A"]].to_numpy())
    # SemEval V-reg is valence-only (EI-reg hurts arousal); rescale to EmoBank's 1-5 V scale.
    v_sv = rescale_to_emobank(semeval_df["V_raw"], eb_df["V"])
    v_texts = pd.concat([eb_df["text"], semeval_df["text"]], ignore_index=True)
    v_y = np.concatenate([eb_df["V"].to_numpy(), v_sv])
    v_w = np.concatenate([np.ones(len(eb_df)), np.full(len(semeval_df), semeval_weight)])
    return model.fit(eb_df["text"], eb_df[["V", "A"]].to_numpy(), v_texts=v_texts, v_targets=v_y, v_sample_weight=v_w)


def tune_and_evaluate(
    df: pd.DataFrame, *, semeval_df: pd.DataFrame | None = None, semeval_weight: float = 1.0,
    v_params: dict | None = None, a_params: dict | None = None, punctuation: bool = False,
) -> tuple[DualAxisTextModel, dict]:
    """Tune alpha per axis on dev, report test once, refit on train+dev (+ optional SemEval V-reg)."""
    vp = DEFAULT_V_PARAMS if v_params is None else v_params
    ap = DEFAULT_A_PARAMS if a_params is None else a_params
    parts = {s: df[df.split == s] for s in ("train", "dev", "test")}
    dev_scores = {}
    for alpha in ALPHAS:
        m = _fit_dual(parts["train"], alpha, alpha, vp, ap, semeval_df, semeval_weight,
                      punctuation=punctuation)
        dev_scores[alpha] = spearman_by_axis(parts["dev"][["V", "A"]].to_numpy(), m.predict(parts["dev"].text))
    best_v = max(ALPHAS, key=lambda a: dev_scores[a]["V"])
    best_a = max(ALPHAS, key=lambda a: dev_scores[a]["A"])

    start = time.perf_counter()
    model = _fit_dual(parts["train"], best_v, best_a, vp, ap, semeval_df, semeval_weight,
                      punctuation=punctuation)
    fit_s = time.perf_counter() - start
    test_true = parts["test"][["V", "A"]].to_numpy()
    test_pred = model.predict(parts["test"].text)
    test = spearman_by_axis(test_true, test_pred)

    train_dev = pd.concat([parts["train"], parts["dev"]], ignore_index=True)
    final = _fit_dual(train_dev, best_v, best_a, vp, ap, semeval_df, semeval_weight,
                      punctuation=punctuation)
    report = {
        "alpha": {"V": best_v, "A": best_a},
        "punctuation": punctuation,
        "v_params": vp,
        "a_params": ap,
        "semeval_n": 0 if semeval_df is None else len(semeval_df),
        "semeval_weight": semeval_weight if semeval_df is not None else 0.0,
        "dev_spearman": dev_scores,
        "test_spearman": test,
        "test_pearson": pearson_by_axis(test_true, test_pred),
        "fit_seconds_train": round(fit_s, 1),
        "n_train": len(parts["train"]),
        "n_test": len(parts["test"]),
    }
    return final, report


def fit_text_model(
    use_semeval: bool = True, semeval_weight: float = 1.0, punctuation: bool = False,
) -> tuple[DualAxisTextModel, dict]:
    """Tune and fit the text model; `use_semeval=False` trains on EmoBank only (v7 teacher).

    SemEval V-reg is also skipped when its files are absent, as in the `train` command.
    """
    semeval = None
    if use_semeval and SEMEVAL_VREG_DIR.exists():
        semeval = load_semeval_vreg()
    return tune_and_evaluate(
        load_emobank(), semeval_df=semeval, semeval_weight=semeval_weight, punctuation=punctuation
    )


def predict_targets(model: Pipeline | DualAxisTextModel, texts: pd.Series) -> pd.DataFrame:
    """Predict target-named scores on EmoBank's 1-5 scale (rescaled downstream via `human_output_scale`)."""
    pred = model.predict(texts.fillna("").astype(str))
    return pd.DataFrame(pred, columns=list(AXES.values()), index=texts.index)


def agreement_with_nrc(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Spearman between the EmoBank model and the provided NRC means, per parliament."""
    nrc = {config.TARGETS[0]: "nrc_V_mean", config.TARGETS[1]: "nrc_A_mean"}
    rows = []
    for source, idx in df.groupby("source").groups.items():
        row = {"source": source, "n": len(idx)}
        for target, col in nrc.items():
            row[f"rho_{col}"] = float(spearmanr(scores.loc[idx, target], df.loc[idx, col]).statistic)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: `train` (tune, evaluate, save) or `score` (apply to a contest dataset)."""
    from hparis.data import load

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    tr_p = sub.add_parser("train")
    tr_p.add_argument("--no-semeval", action="store_true", help="Train on EmoBank only.")
    tr_p.add_argument("--semeval-weight", type=float, default=1.0)
    tr_p.add_argument("--punctuation", action="store_true",
                      help="Keep expressive punctuation tokens and explicit punctuation features.")
    sc = sub.add_parser("score")
    sc.add_argument("--name", default="sample_x_test")
    sc.add_argument("--nrows", type=int, default=None)
    args = p.parse_args()

    if args.cmd == "train":
        model, report = fit_text_model(
            use_semeval=not args.no_semeval, semeval_weight=args.semeval_weight,
            punctuation=args.punctuation,
        )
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
    # Run through the package module so pickled classes are saved as
    # hparis.emobank.DualAxisTextModel, not __main__.DualAxisTextModel (unloadable elsewhere).
    from hparis.emobank import main as package_main

    package_main()
