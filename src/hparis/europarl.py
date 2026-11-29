# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Europarl v7 cross-lingual silver-label projection for French speeches (optional).

Scores the English side of 60k aligned Europarl v7 (fr-en) sentences with `EnsembleScorer`
and trains a French TF-IDF (words 1-2 + chars 3-5) + Ridge model from scratch.
`docs/EUROPARL_FR.md` N13: CV Pearson 0.850 V / 0.772 A, but FR reaction AUC 0.396 vs
0.521 for `FrenchBridge`; kept as an optional standalone artifact (`models/europarl_fr.joblib`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import FeatureUnion, Pipeline

from hparis import config
from hparis.ensemble_text import PEAK_TOP_K, chunked_model, combine_scores, lexicon_peak

EUROPARL_DIR = config.ROOT / "data" / "external" / "europarl"
EUROPARL_SAMPLE_FILE = EUROPARL_DIR / "europarl_fr_en_60k.tsv"
EUROPARL_MODEL_FILE = config.MODELS_DIR / "europarl_fr.joblib"
DEFAULT_ALPHAS = (1.0, 3.0, 10.0, 30.0)
VALENCE, AROUSAL = config.TARGETS


def load_europarl_sample(
    path: Path = EUROPARL_SAMPLE_FILE, nrows: int | None = None,
) -> pd.DataFrame:
    """Load sampled Europarl v7 aligned fr-en sentence pairs."""
    df = pd.read_csv(path, sep="\t", nrows=nrows)
    return df.dropna(subset=["en", "fr"]).reset_index(drop=True)


def _score_en_batch(ensemble: object, texts: pd.Series) -> pd.DataFrame:
    """Score one batch of raw English sentences using text-only ensemble components."""
    empty = pd.DataFrame(np.nan, index=texts.index, columns=config.TARGETS)
    comps: dict[str, pd.DataFrame] = {"emobank": empty.copy(), "warriner": empty.copy()}
    comps["emobank"].loc[:, :] = np.asarray(ensemble.emobank_model.predict(texts), dtype=float)
    war = ensemble.warriner.score(texts)
    comps["warriner"].loc[:, :] = war[["valence", "arousal"]].to_numpy(dtype=float)

    if getattr(ensemble, "vader", None) is not None:
        comps["vader"] = empty.copy()
        vad = ensemble.vader.score_sentences(texts)
        comps["vader"].loc[:, :] = vad[["valence", "arousal"]].to_numpy(dtype=float)

    if getattr(ensemble, "arousal_peaks", False):
        comps["lex_peak"] = empty.copy()
        debias = getattr(ensemble, "debias_peaks", True)
        top_k = PEAK_TOP_K if debias else None
        sig_en = ensemble.peak_params.get("warriner_std", 0.0) if debias else 0.0
        comps["lex_peak"].loc[:, AROUSAL] = lexicon_peak(
            ensemble.warriner, texts, top_k=top_k, within_std=sig_en,
        ).to_numpy(dtype=float)

    if getattr(ensemble, "transfer_sent", None) is not None:
        comps["transfer_sent"] = empty.copy()
        comps["transfer_sent"].loc[:, :] = ensemble.transfer_sent.predict_texts(texts).to_numpy(dtype=float)

    if getattr(ensemble, "intensity", None) is not None:
        comps["intensity"] = empty.copy()
        comps["intensity"].loc[:, AROUSAL] = ensemble.intensity.predict_texts(texts).to_numpy(dtype=float)

    if getattr(ensemble, "arousal_lex", None) is not None:
        lex = ensemble.arousal_lex.score(texts)
        for name in ("glasgow", "nrc_ail"):
            comps[name] = empty.copy()
            comps[name].loc[:, AROUSAL] = lex[name].to_numpy(dtype=float)

    if getattr(ensemble, "hansard_lex", None) is not None:
        comps["hansard"] = empty.copy()
        comps["hansard"].loc[:, VALENCE] = ensemble.hansard_lex.score(texts).to_numpy(dtype=float)

    drop = getattr(ensemble, "drop", {})
    z_by_target = {
        t: pd.DataFrame({
            n: (c[t] - ensemble.stats[n][t][0]) / ensemble.stats[n][t][1]
            for n, c in comps.items()
            if n in ensemble.stats
            and n not in set(drop.get(t, []))
            and np.isfinite(ensemble.stats[n][t][1])
        })
        for t in config.TARGETS
    }
    lang = pd.Series("en", index=texts.index)
    combined = combine_scores(
        z_by_target, comps, lang,
        meta=getattr(ensemble, "meta", None),
        arousal_teacher_mix=getattr(ensemble, "arousal_teacher_mix", 0.0),
        family_weighting=getattr(ensemble, "family_weighting", False),
    )
    out = {}
    for t in config.TARGETS:
        mean_z = combined[t]
        if getattr(ensemble, "restandardize", False) and "combined" in ensemble.stats:
            c_mu, c_sd = ensemble.stats["combined"][t]
            mean_z = (mean_z - c_mu) / c_sd
        mu, sd = ensemble.output_scale.get(t, ensemble.stats["output"][t])
        out[t] = (mu + sd * mean_z).clip(0.0, 1.0)
    return pd.DataFrame(out, index=texts.index)


def score_english_sentences(
    ensemble: object, texts: pd.Series, batch_size: int = 10_000,
) -> pd.DataFrame:
    """Score raw English sentences in memory-bounded batches."""
    s = texts.fillna("").astype(str)
    if len(s) <= batch_size:
        return _score_en_batch(ensemble, s)
    parts = [_score_en_batch(ensemble, s.iloc[i:i + batch_size]) for i in range(0, len(s), batch_size)]
    return pd.concat(parts).reindex(s.index)


def build_fr_pipeline(
    alpha: float = 3.0, max_features: int = 80_000, min_df: int = 5,
) -> Pipeline:
    """TF-IDF words (1-2) + char_wb (3-5) -> Ridge regressor."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df, max_features=max_features,
            sublinear_tf=True, dtype=np.float32,
        )),
        ("chars", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=max_features,
            sublinear_tf=True, dtype=np.float32,
        )),
    ])
    return Pipeline([("tfidf", features), ("ridge", Ridge(alpha=alpha))])


def _oof_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pearson and Spearman correlations per target on out-of-fold predictions."""
    metrics: dict[str, float] = {}
    for i, axis in enumerate(("valence", "arousal")):
        metrics[f"{axis}_pearson"] = float(pearsonr(y_true[:, i], y_pred[:, i]).statistic)
        metrics[f"{axis}_spearman"] = float(spearmanr(y_true[:, i], y_pred[:, i]).statistic)
    metrics["mean_pearson"] = 0.5 * (metrics["valence_pearson"] + metrics["arousal_pearson"])
    return metrics


@dataclass
class EuroparlFrScorer:
    """French TF-IDF + Ridge scorer trained on Europarl cross-lingual silver labels."""

    alpha: float = 3.0
    chunk_words: int = 50
    max_features: int = 80_000
    min_df: int = 5
    pipeline: Pipeline | None = None
    cv_fidelity: dict = field(default_factory=dict)

    def fit(
        self,
        texts: pd.Series,
        targets: pd.DataFrame,
        groups: pd.Series | np.ndarray | None = None,
        alphas: tuple[float, ...] = DEFAULT_ALPHAS,
        n_splits: int = 5,
    ) -> EuroparlFrScorer:
        """Tune `alpha` by grouped CV, record OOF fidelity, and refit on all texts."""
        x_txt = texts.fillna("").astype(str).reset_index(drop=True)
        y = targets[config.TARGETS].to_numpy(dtype=float)
        if groups is not None and len(np.unique(groups)) >= n_splits:
            splits = list(GroupKFold(n_splits=n_splits).split(x_txt, y, groups))
        else:
            splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=config.SEED).split(x_txt))

        feat = build_fr_pipeline(self.alpha, self.max_features, self.min_df).named_steps["tfidf"]
        x_mat = feat.fit_transform(x_txt)
        best_alpha, best_score, best_metrics = alphas[0], -np.inf, {}
        for alpha in alphas:
            oof = np.zeros_like(y)
            for tr, va in splits:
                reg = Ridge(alpha=alpha).fit(x_mat[tr], y[tr])
                oof[va] = reg.predict(x_mat[va])
            m = _oof_metrics(y, oof)
            if m["mean_pearson"] > best_score:
                best_alpha, best_score, best_metrics = float(alpha), m["mean_pearson"], m

        self.alpha = best_alpha
        self.cv_fidelity = best_metrics
        self.pipeline = Pipeline([("tfidf", feat), ("ridge", Ridge(alpha=self.alpha).fit(x_mat, y))])
        return self

    def predict_texts(self, texts: pd.Series) -> pd.DataFrame:
        """Predict `[0, 1]` valence and arousal for raw French texts."""
        if self.pipeline is None:
            raise RuntimeError("EuroparlFrScorer must be fitted (or loaded) before predict")
        s = texts.fillna("").astype(str)
        if self.chunk_words > 0:
            preds = chunked_model(self.pipeline, s, self.chunk_words)
        else:
            raw = np.asarray(self.pipeline.predict(s), dtype=float)
            preds = pd.DataFrame(raw, index=s.index, columns=config.TARGETS)
        return preds.clip(0.0, 1.0)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict `[0, 1]` valence and arousal for a DataFrame with `clean_text`."""
        return self.predict_texts(df[config.TEXT_COL])

    def save(self, path: Path = EUROPARL_MODEL_FILE) -> None:
        """Persist fitted French Europarl scorer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = EUROPARL_MODEL_FILE) -> EuroparlFrScorer:
        """Load a fitted French Europarl scorer."""
        return joblib.load(path)
