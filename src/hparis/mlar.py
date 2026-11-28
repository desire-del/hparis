# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""MLAR-0: minimal multi-view latent affect model (docs/MLAR.md).

Three families of views with (assumed) independent errors, per axis and language:
- F1 (NRC lexical): the learned lexicon `textlex`, taught by the NRC means;
- F2 (distributional, no teacher): projection of the provided GloVe means on an axis
  defined by hand-picked seed words (Rheault et al. 2016 style);
- F3 (linguistic markers, no teacher): rank composites of provided rhetoric columns.

One factor per axis and language, z, is identified from the CROSS-family correlations
only (triads): corr(F_j, F_k) = l_j l_k. Views are combined with factor-score weights
l / (1 - l^2). When the three correlations are not all positive, no common factor is
identifiable and F1 is kept alone. No contest label is used anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from hparis import config

GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
AXES = {"V": config.TARGETS[0], "A": config.TARGETS[1]}
MAX_LOADING = 0.95  # cap: a loading of 1 would give an infinite weight

# Hand-picked seed words: general emotion vocabulary, no parliamentary term, no name, no
# external lexicon (chosen for this project, heuristic; documented in docs/MLAR.md).
SEEDS = {
    ("en", "V", "+"): "good great excellent wonderful happy glad delighted pleased proud grateful "
                      "hopeful success successful positive best better nice love joy fortunate",
    ("en", "V", "-"): "bad terrible awful horrible disgraceful shameful shame sad unhappy angry "
                      "fear afraid worse worst failure wrong negative disaster tragic appalling",
    ("en", "A", "+"): "outrage outrageous furious angry scandal scandalous shocking appalling urgent "
                      "alarming terrifying incredible extraordinary amazing thrilled excited "
                      "passionate attack threat danger",
    ("en", "A", "-"): "calm quiet peaceful gentle routine ordinary simple modest steady gradual "
                      "relaxed moderate usual normal slight minor patient tranquil",
    ("fr", "V", "+"): "bon bonne excellent excellente formidable heureux heureuse ravi ravie content "
                      "fier fière reconnaissant espoir succès réussite positif meilleur merveilleux "
                      "joie chance",
    ("fr", "V", "-"): "mauvais mauvaise terrible affreux honteux honte triste malheureux colère peur "
                      "pire échec négatif désastre catastrophe tragique scandaleux scandale "
                      "inadmissible",
    ("fr", "A", "+"): "scandale scandaleux inadmissible furieux colère choquant honteux urgent urgence "
                      "alarmant incroyable extraordinaire formidable passionné combat attaque menace "
                      "danger",
    ("fr", "A", "-"): "calme tranquille paisible serein sereine simple modeste ordinaire habituel "
                      "normal progressif modéré patient léger mineur doux apaisé",
}
# Valence uses ONE direction learned on English speeches (GloVe is computed on the English
# translation for every speech, and this direction transfers to French better than the French
# one). Arousal directions do not transfer across languages, so each language keeps its own.
VALENCE_DIRECTION_LANG = "en"

LINGUISTIC = {
    "V": (["en_positive_frame_density", "native_positive_frame_density", "en_thanks_density",
           "en_cooperation_density"],
          ["en_negative_frame_density", "native_negative_frame_density",
           "en_confrontation_density"]),
    "A": (["exclamation_density", "native_exclamation_sentence_fraction",
           "repeated_punctuation_density", "uppercase_word_fraction", "en_intensifier_density",
           "en_emphasis_density"],
          ["en_downtoner_density"]),
}
NEEDED_COLS = [config.ID_COL, config.TEXT_COL, "source", "lang", "log_n_words", *GLOVE,
               *sorted({c for pos, neg in LINGUISTIC.values() for c in pos + neg})]


def length_free_glove(df: pd.DataFrame) -> np.ndarray:
    """GloVe means with the linear effect of log length removed, standardised (one language)."""
    z = df[GLOVE].to_numpy(float)
    design = np.c_[np.ones(len(df)), df["log_n_words"].to_numpy(float)]
    z = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
    return (z - z.mean(axis=0)) / z.std(axis=0)


def seed_presence(texts: pd.Series, seeds: str) -> np.ndarray:
    """True where the text contains at least one of the seed words (lowercased tokens)."""
    vocab = sorted(set(seeds.split()))
    cv = CountVectorizer(vocabulary=vocab, token_pattern=r"(?u)\b\w+\b", binary=True)
    return np.asarray(cv.transform(texts.astype(str)).sum(axis=1)).ravel() > 0


def seed_direction(z: np.ndarray, texts: pd.Series, pos: str, neg: str) -> np.ndarray:
    """Unit vector: mean of speeches with positive seeds minus those with negative seeds."""
    p, n = seed_presence(texts, pos), seed_presence(texts, neg)
    if not (p & ~n).any() or not (n & ~p).any():
        raise ValueError("no speech contains only positive (or only negative) seeds")
    d = z[p & ~n].mean(axis=0) - z[n & ~p].mean(axis=0)
    return d / np.linalg.norm(d)


def glove_axes(df: pd.DataFrame) -> pd.DataFrame:
    """F2 views (`F2_V`, `F2_A`): projection of the length-free GloVe means on seed axes."""
    z = {lang: length_free_glove(d) for lang, d in df.groupby("lang")}
    texts = {lang: d[config.TEXT_COL] for lang, d in df.groupby("lang")}

    def direction(lang: str, axis: str) -> np.ndarray:
        return seed_direction(z[lang], texts[lang], SEEDS[(lang, axis, "+")],
                              SEEDS[(lang, axis, "-")])

    d_v = direction(VALENCE_DIRECTION_LANG, "V")
    out = pd.DataFrame(index=df.index, columns=["F2_V", "F2_A"], dtype=float)
    for lang, d in df.groupby("lang"):
        out.loc[d.index, "F2_V"] = z[lang] @ d_v
        out.loc[d.index, "F2_A"] = z[lang] @ direction(lang, "A")
    return out


def linguistic_views(df: pd.DataFrame) -> pd.DataFrame:
    """F3 views (`F3_V`, `F3_A`): mean percentile rank of positive minus negative markers."""
    out = {}
    for axis, (pos, neg) in LINGUISTIC.items():
        ranks = {c: df[c].rank(pct=True) for c in pos + neg}
        out[f"F3_{axis}"] = (sum(ranks[c] for c in pos) / len(pos)
                             - sum(ranks[c] for c in neg) / len(neg))
    return pd.DataFrame(out, index=df.index)


def length_free_ranks(view: pd.Series, log_words: pd.Series, bins: int = 20) -> pd.Series:
    """Percentile rank with the mean of each length bin removed (avoids length-driven links)."""
    r = view.rank(pct=True)
    b = pd.qcut(log_words, bins, duplicates="drop")
    return r - r.groupby(b, observed=True).transform("mean")


def triad_loadings(r12: float, r13: float, r23: float) -> np.ndarray | None:
    """Loadings of 3 views on one factor from their correlations, or None if not identifiable."""
    if min(r12, r13, r23) <= 0:
        return None
    lam = np.sqrt([r12 * r13 / r23, r12 * r23 / r13, r13 * r23 / r12])
    return np.minimum(lam, MAX_LOADING)


def factor_weights(lam: np.ndarray) -> np.ndarray:
    """Factor-score weights l / (1 - l^2), normalised to sum to 1."""
    w = lam / (1.0 - lam**2)
    return w / w.sum()


def fit_weights(views: pd.DataFrame, log_words: pd.Series, lang: pd.Series) -> dict:
    """Per (axis, language): cross-family correlations, loadings and weights (or None)."""
    fit = {}
    for axis in AXES:
        for lg in sorted(lang.unique()):
            m = lang == lg
            cols = [f"F1_{axis}", f"F2_{axis}", f"F3_{axis}"]
            r = views.loc[m, cols].apply(lambda s, m=m: length_free_ranks(s, log_words[m])).corr()
            r12, r13, r23 = r.iloc[0, 1], r.iloc[0, 2], r.iloc[1, 2]
            lam = triad_loadings(r12, r13, r23)
            fit[(axis, lg)] = {"corr": (r12, r13, r23), "loadings": lam,
                               "weights": None if lam is None else factor_weights(lam)}
    return fit


def combine(views: pd.DataFrame, lang: pd.Series, fit: dict) -> pd.DataFrame:
    """Combined score per axis, on the scale of F1 (F1's mean and spread kept per language).

    Views are standardised within each language, mixed with the fitted weights, then mapped
    back to F1's language mean and standard deviation, so the between-language structure of
    the learned lexicon is preserved. Without an identifiable factor, F1 is returned as is.
    """
    out = pd.DataFrame(index=views.index, columns=list(AXES.values()), dtype=float)
    for (axis, lg), f in fit.items():
        m = lang == lg
        f1 = views.loc[m, f"F1_{axis}"]
        if f["weights"] is None:
            out.loc[m, AXES[axis]] = f1
            continue
        z = views.loc[m, [f"F1_{axis}", f"F2_{axis}", f"F3_{axis}"]]
        z = (z - z.mean()) / z.std(ddof=0)
        mix = z.to_numpy() @ f["weights"]
        out.loc[m, AXES[axis]] = f1.mean() + f1.std(ddof=0) * (mix - mix.mean()) / mix.std()
    return out
