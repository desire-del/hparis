# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""In-domain text lexicon learned from the NRC speech means (docs/LEXIQUE_APPRIS.md).

Per language, a TF-IDF of words and word pairs on the ORIGINAL text feeds a Ridge
regression of the NRC speech mean (`nrc_V_mean`, `nrc_A_mean`). Each speech is weighted by
its reliability n / (n + k), with n NRC words and k from `hparis.lexicon.NRCShrinkage`.
No contest label is used; the model is trained from scratch (no pretrained resource).

- Speeches without any NRC word (`nrc_no_hit`, from `make preprocess`) are not used for
  training, since their 0.5 is a fallback, but they get a prediction from their words.
- Name-like tokens (almost always capitalised) are removed from the vocabulary: the model
  must not attach an emotion to a person (contest rules, Art. 7 bis).
- `cross_fit_predict` predicts every row with a model that did not see it (folds grouped
  by exact text), so the score stays distinct from the raw NRC mean of the same row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge

from hparis import config
from hparis.cv import make_folds
from hparis.lexicon import AXES, NRCShrinkage

TOKEN = r"(?u)\b\w\w+\b|[!?]"
NEEDED_COLS = [config.TEXT_COL, "source", "lang", "nrc_no_hit", "nrc_n_hits",
               "nrc_hit_count_log", *[c for pair in AXES.values() for c in pair]]


def name_like_tokens(texts: pd.Series, min_count: int = 20, cap_share: float = 0.9) -> set[str]:
    """Lowercased tokens seen at least `min_count` times, capitalised in >= `cap_share` of them.

    Common words are often written in lowercase, even if they start sentences; person and
    place names almost never are. Institutional words (e.g. "Gouvernement") may also be
    removed: no loss for an emotion score.
    """
    cv = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    counts = pd.Series(np.asarray(cv.fit_transform(texts.astype(str)).sum(axis=0)).ravel(),
                       index=cv.get_feature_names_out())
    lower = counts.index.str.lower()
    total = counts.groupby(lower).sum()
    capitalised = counts[counts.index.str[0].str.isupper()]
    capitalised = capitalised.groupby(capitalised.index.str.lower()).sum()
    share = capitalised.reindex(total.index, fill_value=0) / total
    return set(total.index[(total >= min_count) & (share >= cap_share)])


def make_vectorizer(stop_words: set[str], min_df: int = 5,
                    max_features: int = 300_000) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=max_features,
                           sublinear_tf=True, token_pattern=TOKEN,
                           stop_words=sorted(stop_words) or None)


def reliability_weights(df: pd.DataFrame, shrink: NRCShrinkage, target: str) -> np.ndarray:
    """n / (n + k): inverse of the relative noise of a speech's NRC mean."""
    params = shrink.params[target]
    k = df["source"].map(lambda s: params.get(s, params["__all__"])["k"]).to_numpy(float)
    n = df["nrc_n_hits"].to_numpy(float)
    return n / (n + k)


def cross_fit_predict(df: pd.DataFrame, n_folds: int = 3, alpha: float = 3.0,
                      min_df: int = 5, min_name_count: int = 20) -> pd.DataFrame:
    """Out-of-fold lexicon score for every row, one model per language.

    `df` needs NEEDED_COLS (output of `make preprocess`). It may mix train and test: the
    NRC columns exist for both and no contest label is used. Returns one column per
    target in config.TARGETS, indexed like `df`, on the NRC 0-1 scale.
    """
    shrink = NRCShrinkage().fit(df)
    out = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
    for _, d in df.groupby("lang"):
        texts = d[config.TEXT_COL].astype(str)
        stop = name_like_tokens(texts, min_count=min_name_count)
        X = make_vectorizer(stop, min_df=min_df).fit_transform(texts)
        folds = make_folds(texts, n_splits=n_folds)
        labelled = (d["nrc_no_hit"] == 0).to_numpy()
        for target, (mean_col, _) in AXES.items():
            y = d[mean_col].to_numpy(float)
            w = reliability_weights(d, shrink, target)
            pred = np.empty(len(d))
            for fold in range(n_folds):
                train, valid = (folds != fold) & labelled, folds == fold
                center = np.average(y[train], weights=w[train])
                model = Ridge(alpha=alpha, solver="sparse_cg", max_iter=300, tol=1e-4)
                model.fit(X[train], y[train] - center, sample_weight=w[train])
                pred[valid] = model.predict(X[valid]) + center
            out.loc[d.index, target] = pred
    return out
