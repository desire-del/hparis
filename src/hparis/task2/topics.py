# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Global (cross-lingual) and local (per-parliament) topics, all fitted from scratch.

Global: the provided GloVe means were computed on an English translation of every speech,
so they are the only cross-lingual view in the package. A lexical model (TF-IDF, LDA) on the
original texts splits French from English before any topic (measured in phase 1).
Local: TF-IDF on the original language of one parliament, NMF (soft topic shares).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

MIN_WORDS = 6   # below: interjections ("Très bien !", "Hear, hear"), no semantic content

FR_STOP = {"a", "à", "afin", "ai", "aie", "aient", "ainsi", "alors", "as", "au", "aucun", "aucune", "aujourd", "auquel", "aussi", "autre", "autres", "aux", "avaient", "avais", "avait", "avant", "avec", "avez", "aviez", "avions", "avoir", "avons", "ayant", "b", "bien", "c", "ça", "car", "ce", "ceci", "cela", "celle", "celles", "celui", "cent", "ces", "cet", "cette", "ceux", "chacun", "chaque", "chez", "ci", "comme", "comment", "d", "dans", "de", "des", "deux", "devant", "doit", "donc", "dont", "du", "elle", "elles", "en", "encore", "entre", "es", "est", "et", "étaient", "étais", "était", "été", "être", "eu", "eux", "faire", "fait", "faut", "font", "hui", "il", "ils", "j", "je", "jusqu", "l", "la", "là", "le", "les", "leur", "leurs", "lui", "m", "ma", "mais", "me", "même", "mêmes", "mes", "moi", "mon", "n", "ne", "ni", "non", "nos", "notre", "nous", "on", "ont", "or", "ou", "où", "par", "parce", "pas", "peu", "peut", "peuvent", "plus", "pour", "pourquoi", "pourrait", "qu", "quand", "que", "quel", "quelle", "quelles", "quels", "qui", "quoi", "s", "sa", "sans", "se", "ses", "si", "sien", "soit", "sommes", "son", "sont", "sous", "suis", "sur", "t", "ta", "te", "tes", "toi", "ton", "tous", "tout", "toute", "toutes", "très", "tu", "un", "une", "unes", "uns", "vos", "votre", "vous", "y", "dire", "dit", "fois", "ici", "déjà", "madame", "monsieur", "mesdames", "messieurs", "chers", "collègues", "cher", "chère", "président", "présidente", "ministre", "secrétaire", "état", "rapporteur", "rapporteure", "collègue", "mme", "mm", "o", "oui", "lors", "sera", "serait", "seront", "ailleurs", "auprès", "vers", "point", "cas", "ans", "an"}
EN_EXTRA = {"hon", "honourable", "gentleman", "lady", "member", "members", "friend", "mr", "mrs", "ms", "speaker", "madam", "deputy", "minister", "secretary", "right", "house", "bill", "clause", "amendment", "amendments", "chairman", "chair", "senator", "senators", "gentlewoman", "president", "yield", "time", "say", "said", "think", "know", "going", "people", "want", "make", "way", "just", "like", "does", "did", "don", "let", "ve", "ll", "s", "t"}
EN_STOP = set(ENGLISH_STOP_WORDS) | EN_EXTRA
TOKEN = r"(?u)\b[^\W\d_][^\W\d_'’-]{2,}\b"


def stop_words(lang: str) -> list[str]:
    return sorted(FR_STOP if lang == "fr" else EN_STOP)


# ---------------------------------------------------------------- global (GloVe) topics
def glove_space(glove: np.ndarray, fit_rows: np.ndarray, n_remove: int = 1):
    """Centre on a balanced sample, drop the top principal direction(s), L2-normalise.

    The first direction of averaged word vectors mostly encodes frequency / length, not
    topic ("all-but-the-top" post-processing); it is removed before clustering.
    """
    mu = glove[fit_rows].mean(0)
    x = glove[fit_rows] - mu
    _, _, vt = np.linalg.svd(x[:: max(1, len(x) // 50000)], full_matrices=False)
    top = vt[:n_remove]

    def transform(g: np.ndarray) -> np.ndarray:
        z = g - mu
        z = z - (z @ top.T) @ top
        return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    return transform


def soft_assign(z: np.ndarray, centers: np.ndarray, temp: float) -> np.ndarray:
    """Soft topic shares from cosine similarity (softmax with temperature)."""
    c = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    s = (z @ c.T) / temp
    s -= s.max(1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def fit_global(z_fit: np.ndarray, k: int, seed: int = 0) -> KMeans:
    return KMeans(n_clusters=k, n_init=4, random_state=seed).fit(z_fit)


# ---------------------------------------------------------------- local (lexical) topics
def proper_nouns(texts: pd.Series, keep: set[str], share: float = 0.85) -> set[str]:
    """Tokens written with a capital in more than `share` of their uses (mostly names).

    Removed from topic vocabularies so that no topic is defined by a person (contest
    rules on personal data); `keep` protects the organisers' theme terms (e.g. Europe).
    """
    cv = CountVectorizer(lowercase=False, token_pattern=TOKEN, min_df=10)
    x = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    cnt = np.asarray(x.sum(0)).ravel()
    low = pd.Series(cnt, index=pd.Index(vocab).str.lower())
    is_cap = pd.Series(cnt * np.array([v[:1].isupper() for v in vocab]), index=low.index)
    sh = is_cap.groupby(level=0).sum() / low.groupby(level=0).sum()
    return set(sh[sh > share].index) - keep


def tfidf(texts: pd.Series, lang: str, max_features: int = 20000,
          extra_stop: set[str] | None = None) -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, stop_words=sorted(set(stop_words(lang))
                                                             | (extra_stop or set())),
                           token_pattern=TOKEN, min_df=20, max_df=0.25,
                           max_features=max_features, sublinear_tf=True,
                           dtype=np.float32).fit(texts)


def fit_local(method: str, x, k: int, seed: int = 0):
    """Return (doc-topic matrix, topic-word matrix) for 'nmf', 'lda' or 'svdkm'."""
    if method == "nmf":
        m = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=300,
                alpha_W=0.0, l1_ratio=0.0)
        w = m.fit_transform(x)
        return w, m.components_, m
    if method == "lda":
        m = LatentDirichletAllocation(n_components=k, learning_method="online", batch_size=2048,
                                      max_iter=10, random_state=seed, n_jobs=1)
        w = m.fit_transform(x)
        return w, m.components_, m
    if method == "svdkm":
        svd = TruncatedSVD(100, random_state=seed)
        z = svd.fit_transform(x)
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        km = KMeans(k, n_init=4, random_state=seed).fit(z)
        w = np.eye(k, dtype=np.float32)[km.labels_]
        comp = np.vstack([np.asarray(x[km.labels_ == j].mean(0)).ravel() for j in range(k)])
        return w, comp, (svd, km)
    raise ValueError(method)


def top_words(comp: np.ndarray, vocab: np.ndarray, n: int = 10) -> list[list[str]]:
    return [list(vocab[np.argsort(-c)[:n]]) for c in comp]


def npmi_coherence(tops: list[list[str]], texts: pd.Series, lang: str) -> float:
    """Mean NPMI of top-word pairs from document co-occurrence on held-out texts."""
    words = sorted({w for t in tops for w in t})
    cv = CountVectorizer(vocabulary=words, binary=True, token_pattern=TOKEN, lowercase=True)
    b = cv.transform(texts).astype(np.float32)
    n = b.shape[0]
    p = np.asarray(b.sum(0)).ravel() / n
    co = (b.T @ b).toarray() / n
    idx = {w: i for i, w in enumerate(words)}
    vals = []
    for t in tops:
        ids = [idx[w] for w in t]
        for a in range(len(ids)):
            for c in range(a + 1, len(ids)):
                i, j = ids[a], ids[c]
                pij = co[i, j]
                if pij <= 0 or p[i] <= 0 or p[j] <= 0:
                    vals.append(-1.0)
                    continue
                vals.append(np.log(pij / (p[i] * p[j])) / -np.log(pij))
    return float(np.mean(vals))


def diversity(tops: list[list[str]]) -> float:
    allw = [w for t in tops for w in t]
    return len(set(allw)) / len(allw)


def topic_stability(comp_a: np.ndarray, comp_b: np.ndarray) -> float:
    """Mean best-match cosine between two topic-word matrices (Hungarian matching)."""
    from scipy.optimize import linear_sum_assignment
    a = comp_a / np.linalg.norm(comp_a, axis=1, keepdims=True)
    b = comp_b / np.linalg.norm(comp_b, axis=1, keepdims=True)
    s = a @ b.T
    r, c = linear_sum_assignment(-s)
    return float(s[r, c].mean())


def ctfidf_labels(texts: pd.Series, labels: np.ndarray, lang: str, n: int = 10,
                  k: int | None = None) -> dict[int, list[str]]:
    """Class-based TF-IDF: words that characterise each cluster within one language."""
    cv = CountVectorizer(stop_words=stop_words(lang), token_pattern=TOKEN, min_df=10,
                         max_df=0.3, max_features=30000)
    x = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    k = k or int(labels.max()) + 1
    out = {}
    tot = np.asarray(x.sum(0)).ravel() + 1
    avg = x.sum() / k
    for j in range(k):
        m = labels == j
        if m.sum() < 5:
            out[j] = []
            continue
        tf = np.asarray(x[m].sum(0)).ravel()
        tf = tf / (tf.sum() + 1)
        score = tf * np.log(1 + avg / tot)
        out[j] = list(vocab[np.argsort(-score)[:n]])
    return out


def clean_excerpt(text: str, n: int = 220) -> str:
    """Short excerpt with personal names masked (titles followed by capitalised words)."""
    t = re.sub(r"\b(M\.|Mme|MM\.|Mr\.?|Mrs\.?|Ms\.?|Madame|Monsieur|Senator|Sénateur)\s+"
               r"([A-ZÉÈ][\w'’-]+(\s+[A-ZÉÈ][\w'’-]+)*)", r"\1 [X]", text)
    return t[:n] + ("…" if len(t) > n else "")
