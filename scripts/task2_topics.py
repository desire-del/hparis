# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 phase 1: compare topic methods on samples, then fit global and local topics.

    python scripts/task2_topics.py compare     # method/K selection on balanced samples
    python scripts/task2_topics.py fit         # global + local topics on all 372,812 speeches

Outputs: reports/task2/phase1_*.json|md, figures in reports/task2/fig/, speech-level topic
shares in data/processed/task2/topics_*.parquet (gitignored).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from hparis import config
from hparis.task2 import data
from hparis.task2 import topics as tp

OUT = config.ROOT / "reports" / "task2"
CACHE = data.CACHE
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
rng = np.random.default_rng(config.SEED)


def balanced_sample(df: pd.DataFrame, n_per: int, mask: np.ndarray) -> np.ndarray:
    idx = []
    for s in SOURCES:
        cand = np.flatnonzero(mask & (df["source"].to_numpy() == s))
        idx.append(rng.choice(cand, size=min(n_per, len(cand)), replace=False))
    return np.sort(np.concatenate(idx))


def lang_separation(labels: np.ndarray, is_fr: np.ndarray) -> float:
    """Size-weighted |2*share_FR - 1| over clusters: 0 = mixed (good), 1 = split by language."""
    t = pd.crosstab(labels, is_fr, normalize="index")
    share = t.get(True, pd.Series(0, index=t.index))
    w = pd.Series(labels).value_counts(normalize=True).reindex(t.index)
    base = is_fr.mean()
    # normalise so that a cluster with the corpus FR share scores 0
    dev = np.where(share >= base, (share - base) / (1 - base), (base - share) / base)
    return float((w * dev).sum())


def eta2(labels: np.ndarray, y: np.ndarray) -> float:
    s = pd.Series(y).groupby(labels)
    return float((s.count() * (s.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def compare(args):
    df, glove = data.build()
    subst = df["n_words"].to_numpy() >= tp.MIN_WORDS
    is_fr = (df["lang"] == "fr").to_numpy()
    n_words = df["n_words"].to_numpy()
    loglen = np.log1p(n_words)
    res = {"global": [], "local": []}
    samp = balanced_sample(df, args.n_global, subst)
    t0 = time.perf_counter()

    # --- global candidates
    for n_remove in (0, 1, 2):
        tr = tp.glove_space(glove, samp, n_remove)
        z = tr(glove[samp])
        for k in (10,):
            labs = [tp.fit_global(z, k, seed).labels_ for seed in (0, 1, 2)]
            ari = np.mean([adjusted_rand_score(labs[0], labs[j]) for j in (1, 2)])
            sub = rng.choice(len(z), 8000, replace=False)
            row = {"method": f"glove_kmeans_rm{n_remove}", "k": k,
                       "lang_sep": lang_separation(labs[0], is_fr[samp]),
                       "len_eta2": eta2(labs[0], loglen[samp]), "stability_ari": ari,
                       "silhouette": float(silhouette_score(z[sub], labs[0][sub], metric="cosine")),
                       "min_share": float(np.bincount(labs[0]).min() / len(z))}
            res["global"].append(row)
            print(row, f"{time.perf_counter() - t0:.0f}s", flush=True)
    # lexical global baselines (pooled vocabulary): do they split by language?
    texts = df["clean_text"].iloc[samp]
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words=sorted(tp.FR_STOP | tp.EN_STOP), token_pattern=tp.TOKEN,
                          min_df=20, max_df=0.25, max_features=30000, sublinear_tf=True,
                          dtype=np.float32)
    x = vec.fit_transform(texts)
    for method in ("svdkm", "lda"):
        if method == "lda":
            from sklearn.feature_extraction.text import CountVectorizer
            xc = CountVectorizer(vocabulary=vec.vocabulary_, token_pattern=tp.TOKEN).transform(texts)
            w, _, _ = tp.fit_local("lda", xc, 10)
        else:
            w, _, _ = tp.fit_local("svdkm", x, 10)
        lab = w.argmax(1)
        row = {"method": f"pooled_tfidf_{method}", "k": 10, "lang_sep": lang_separation(lab, is_fr[samp]),
                   "len_eta2": eta2(lab, loglen[samp])}
        res["global"].append(row)
        print(row, flush=True)

    # --- local candidates, one parliament at a time
    for s in SOURCES:
        m = (n_words >= 15) & (df["source"].to_numpy() == s)
        cand = rng.permutation(np.flatnonzero(m))
        fit_i, held_i = cand[: args.n_local], cand[args.n_local: args.n_local + 10000]
        lang = LANG[s]
        vec = tp.tfidf(df["clean_text"].iloc[fit_i], lang)
        x = vec.transform(df["clean_text"].iloc[fit_i])
        vocab = np.array(vec.get_feature_names_out())
        from sklearn.feature_extraction.text import CountVectorizer
        xc = CountVectorizer(vocabulary=vec.vocabulary_, token_pattern=tp.TOKEN).transform(
            df["clean_text"].iloc[fit_i])
        for method in ("nmf", "lda", "svdkm"):
            for k in (10,):
                xin = xc if method == "lda" else x
                t1 = time.perf_counter()
                w0, c0, _ = tp.fit_local(method, xin, k, seed=0)
                secs = time.perf_counter() - t1
                half = rng.permutation(xin.shape[0])[: xin.shape[0] // 2]
                _, c1, _ = tp.fit_local(method, xin[half], k, seed=1)
                tops = tp.top_words(c0, vocab)
                row = {"source": s, "method": method, "k": k,
                           "npmi": tp.npmi_coherence(tops, df["clean_text"].iloc[held_i], lang),
                           "diversity": tp.diversity(tops), "stability": tp.topic_stability(c0, c1),
                           "max_topic_share": float(np.bincount(w0.argmax(1), minlength=k).max()
                                                 / len(w0)),
                           "seconds": secs}
                res["local"].append(row)
                print(row, flush=True)
    (OUT / "phase1_method_comparison.json").write_text(json.dumps(res, indent=1))


def dictionary_hits(df: pd.DataFrame) -> pd.DataFrame:
    """Matches of the organisers' 10 themes (FR terms for FR speeches, EN for EN)."""
    import re
    book = pd.read_excel(config.DATA_RAW / "dictionnaire_thematiques_parlement.xlsx",
                         sheet_name=None, header=None)
    text = df["clean_text"].str.lower()
    is_fr = (df["lang"] == "fr").to_numpy()
    out = {}
    for sheet, tab in book.items():
        rows = tab.iloc[3:].dropna(subset=[1])
        name = sheet[3:].strip()
        hits = np.zeros(len(df), np.int16)
        for col, mask in ((1, is_fr), (2, ~is_fr)):
            terms = [str(t).strip().lower() for t in rows[col] if str(t).strip()]
            pat = r"\b(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len,
                                                                     reverse=True)) + r")\b"
            hits[mask] = text[mask].str.count(pat).to_numpy()
        out[name] = hits
    return pd.DataFrame(out, index=df.index)


def fit(args):
    t0 = time.perf_counter()
    df, glove = data.build()
    n_words = df["n_words"].to_numpy()
    subst = n_words >= tp.MIN_WORDS
    src = df["source"].to_numpy()

    # ---------------- global topics (GloVe, balanced fit)
    samp = balanced_sample(df, args.n_fit, subst)
    tr = tp.glove_space(glove, samp, args.rm)
    km = tp.fit_global(tr(glove[samp]), args.k_global, seed=0)
    c = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    g = np.full(len(df), args.k_global, np.int16)       # K = short interjection
    conf = np.zeros(len(df), np.float32)
    for s0 in range(0, len(df), 50000):
        sl = slice(s0, s0 + 50000)
        z = tr(glove[sl])
        sim = z @ c.T
        g[sl] = np.where(subst[sl], sim.argmax(1), args.k_global)
        conf[sl] = sim.max(1)
    print(f"global topics assigned ({time.perf_counter() - t0:.0f}s)", flush=True)

    labels = {"global": {}, "local": {}}
    for lang in ("fr", "en"):
        m = (df["lang"] == lang).to_numpy() & subst
        words = tp.ctfidf_labels(df["clean_text"][m], g[m], lang, n=12, k=args.k_global)
        for j, w in words.items():
            labels["global"].setdefault(str(j), {})[lang] = w
    # representative speeches: closest to centroid, 25-90 words, one per source
    reps = {}
    for j in range(args.k_global):
        reps[str(j)] = {}
        for s in SOURCES:
            m = np.flatnonzero((g == j) & (src == s) & (n_words >= 25) & (n_words <= 90))
            if len(m):
                best = m[np.argsort(-conf[m])[:1]]
                reps[str(j)][s] = tp.clean_excerpt(df["clean_text"].iloc[best[0]], 240)
    labels["global_examples"] = reps

    # ---------------- organisers' themes
    dic = dictionary_hits(df)
    print(f"dictionary matched ({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---------------- local topics (TF-IDF + NMF per parliament)
    local = np.full(len(df), -1, np.int16)
    lconf = np.zeros(len(df), np.float32)
    book = pd.read_excel(config.DATA_RAW / "dictionnaire_thematiques_parlement.xlsx",
                         sheet_name=None, header=None)
    keep = {w for tab in book.values() for col in (1, 2) for t in tab.iloc[3:, col].dropna()
            for w in str(t).lower().split()}
    for s in SOURCES:
        m = np.flatnonzero(subst & (src == s))
        long_ = np.flatnonzero(subst & (src == s) & (n_words >= args.local_min_words))
        fit_i = rng.choice(long_, size=min(args.n_local_fit, len(long_)), replace=False)
        names_ = tp.proper_nouns(df["clean_text"].iloc[fit_i], keep)
        print(f"{s}: {len(names_)} proper-noun tokens removed", flush=True)
        vec = tp.tfidf(df["clean_text"].iloc[fit_i], LANG[s], extra_stop=names_)
        nmf = tp.NMF(n_components=args.k_local, init="nndsvda", random_state=0, max_iter=300)
        nmf.fit(vec.transform(df["clean_text"].iloc[fit_i]))
        w = nmf.transform(vec.transform(df["clean_text"].iloc[m]))
        tot = w.sum(1)
        local[m] = np.where(tot > 0, w.argmax(1), args.k_local)   # k_local = no topic word
        lconf[m] = np.where(tot > 0, w.max(1) / np.maximum(tot, 1e-9), 0)
        local[(src == s) & ~subst] = args.k_local + 1           # short interjection
        vocab = np.array(vec.get_feature_names_out())
        labels["local"][s] = {str(j): ws for j, ws in
                              enumerate(tp.top_words(nmf.components_, vocab, 12))}
        print(f"local topics {s} ({time.perf_counter() - t0:.0f}s)", flush=True)

    out = pd.DataFrame({"id": df["id"].to_numpy(), "g_topic": g, "g_conf": conf,
                        "l_topic": local, "l_conf": lconf})
    for col in dic.columns:
        out[f"dic_{col}"] = dic[col].to_numpy()
    out.to_parquet(CACHE / "topics.parquet")
    (OUT / "phase1_topic_words.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False))
    print(f"saved ({time.perf_counter() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--n-global", type=int, default=10000)
    c.add_argument("--n-local", type=int, default=15000)
    f = sub.add_parser("fit")
    f.add_argument("--k-global", type=int, default=10)
    f.add_argument("--rm", type=int, default=1)
    f.add_argument("--k-local", type=int, default=10)
    f.add_argument("--n-fit", type=int, default=25000)
    f.add_argument("--n-local-fit", type=int, default=40000)
    f.add_argument("--local-min-words", type=int, default=15)
    args = ap.parse_args()
    {"compare": compare, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
