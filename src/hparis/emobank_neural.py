# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""From-scratch PPMI+SVD word embeddings and supervised heads for EmoBank V/A.

Learns 300-dimensional word embeddings from scratch on English parliamentary speeches
(`uk_commons` and `us_congress` from `data/raw/x_train_final.csv`, streamed in chunks,
at most 200,000 speeches) plus EmoBank sentences, without any pretrained model.
Compares five supervised heads tuned strictly on EmoBank `dev`:
  (a) TF-IDF + Ridge baseline (`hparis.emobank`),
  (b) SIF-weighted embedding average + Ridge,
  (c) Concatenated TF-IDF + SIF embeddings + Ridge,
  (d) `MLPRegressor` on SIF embeddings,
  (e) Per-axis blend of the best heads.

The winning autonomous model (with word embeddings bundled inside) is saved to
`models/emobank_neural.joblib` and exposes `.predict(texts) -> (n, 2)` on [0, 1].
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis.benchmarks import load_parlasent
from hparis.emobank import (
    DEFAULT_A_PARAMS,
    DEFAULT_V_PARAMS,
    PunctuationFeatures,
    build_model,
    load_emobank,
    load_semeval_vreg,
    punct_tokenize,
    rescale_to_emobank,
)

MODEL_FILE = config.MODELS_DIR / "emobank_neural.joblib"
EMB_CACHE_FILE = config.MODELS_DIR / "emobank_ppmi_svd.joblib"
EN_SOURCES = ("uk_commons", "us_congress")
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lower-case English alphabetic tokenization keeping inner apostrophes."""
    return WORD_RE.findall(str(text).lower())


def iter_english_corpus(
    *,
    train_csv: Path | None = None,
    max_speeches: int = 200_000,
    chunksize: int = 50_000,
    seed: int = config.SEED,
    extra_texts: Iterable[str] | None = None,
) -> Iterable[str]:
    """Stream up to `max_speeches` English speeches in chunks, then yield `extra_texts`."""
    csv_path = (config.DATA_RAW / f"{config.TRAIN_FILE}.csv") if train_csv is None else Path(train_csv)
    per_source_cap = max_speeches // 2
    counts = {src: 0 for src in EN_SOURCES}
    # Sample ~46% per chunk so 217k speeches/source yields ~100k/source spread across the file.
    sample_frac = min(1.0, max_speeches / 400_000.0 + 0.05)

    for chunk_idx, chunk in enumerate(
        pd.read_csv(csv_path, usecols=["source", config.TEXT_COL], chunksize=chunksize)
    ):
        en = chunk[chunk["source"].isin(EN_SOURCES)]
        if not en.empty:
            for src in EN_SOURCES:
                rem = per_source_cap - counts[src]
                if rem <= 0:
                    continue
                sub = en[en["source"] == src]
                if sub.empty:
                    continue
                if len(sub) * sample_frac > rem:
                    sub = sub.sample(n=rem, random_state=seed + chunk_idx)
                else:
                    sub = sub.sample(frac=sample_frac, random_state=seed + chunk_idx)
                for txt in sub[config.TEXT_COL].dropna():
                    yield str(txt)
                    counts[src] += 1
                    if counts[src] >= per_source_cap:
                        break
        if all(counts[s] >= per_source_cap for s in EN_SOURCES):
            break

    if extra_texts is not None:
        for txt in extra_texts:
            if isinstance(txt, str) and txt:
                yield txt


class WordEmbeddings:
    """From-scratch PPMI + TruncatedSVD word vectors with SIF sentence encoding."""

    def __init__(
        self,
        vocab: dict[str, int],
        vectors: np.ndarray,
        word_probs: np.ndarray,
    ):
        self.vocab = vocab
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.word_probs = np.asarray(word_probs, dtype=np.float32)
        self.dim = int(self.vectors.shape[1])

    @classmethod
    def fit_ppmi_svd(
        cls,
        corpus_factory: Callable[[], Iterable[str]],
        *,
        dim: int = 300,
        max_vocab: int = 35_000,
        min_count: int = 5,
        window: int = 5,
        cds_alpha: float = 0.75,
        batch_docs: int = 5_000,
        seed: int = config.SEED,
    ) -> WordEmbeddings:
        """Build symmetric distance-weighted PPMI matrix and factorize with TruncatedSVD."""
        t0 = time.perf_counter()
        counts: Counter[str] = Counter()
        n_docs = 0
        for text in corpus_factory():
            counts.update(tokenize(text))
            n_docs += 1

        most_common = [(w, c) for w, c in counts.most_common(max_vocab) if c >= min_count]
        vocab = {w: idx for idx, (w, _) in enumerate(most_common)}
        v_size = len(vocab)
        if v_size == 0:
            raise ValueError("Vocabulary is empty after filtering; check corpus or min_count.")
        total_tokens = float(sum(c for _, c in most_common))
        word_probs = np.array([c / total_tokens for _, c in most_common], dtype=np.float32)
        del counts, most_common

        cooc = sparse.csr_matrix((v_size, v_size), dtype=np.float32)
        rows_buf: list[np.ndarray] = []
        cols_buf: list[np.ndarray] = []
        vals_buf: list[np.ndarray] = []
        docs_in_buf = 0

        def _flush() -> None:
            nonlocal cooc, rows_buf, cols_buf, vals_buf, docs_in_buf
            if not rows_buf:
                return
            r = np.concatenate(rows_buf)
            c = np.concatenate(cols_buf)
            v = np.concatenate(vals_buf)
            batch_mat = sparse.coo_matrix((v, (r, c)), shape=(v_size, v_size), dtype=np.float32).tocsr()
            cooc = cooc + batch_mat
            rows_buf.clear()
            cols_buf.clear()
            vals_buf.clear()
            docs_in_buf = 0

        for text in corpus_factory():
            ids = [vocab[t] for t in tokenize(text) if t in vocab]
            n_tok = len(ids)
            if n_tok >= 2:
                arr = np.asarray(ids, dtype=np.int32)
                max_off = min(window, n_tok - 1)
                for off in range(1, max_off + 1):
                    left = arr[:-off]
                    right = arr[off:]
                    w = np.full(len(left), 1.0 / off, dtype=np.float32)
                    rows_buf.append(left)
                    cols_buf.append(right)
                    vals_buf.append(w)
                    rows_buf.append(right)
                    cols_buf.append(left)
                    vals_buf.append(w)
            docs_in_buf += 1
            if docs_in_buf >= batch_docs:
                _flush()
        _flush()

        # Context distribution smoothing (Levy, Goldberg & Dagan 2015) on sparse COO entries.
        coo = cooc.tocoo()
        del cooc
        row_sum = np.asarray(coo.sum(axis=1)).ravel().astype(np.float64)
        col_pow = np.power(np.maximum(row_sum, 1e-12), cds_alpha)
        z_col = float(col_pow.sum())
        denom = row_sum[coo.row] * col_pow[coo.col]
        ratio = (coo.data.astype(np.float64) * z_col) / np.maximum(denom, 1e-12)
        ppmi_vals = np.maximum(0.0, np.log(np.maximum(ratio, 1e-12))).astype(np.float32)
        ppmi = sparse.csr_matrix((ppmi_vals, (coo.row, coo.col)), shape=(v_size, v_size), dtype=np.float32)
        ppmi.eliminate_zeros()
        del coo, ratio, ppmi_vals

        n_comp = min(dim, max(1, v_size - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        u = svd.fit_transform(ppmi)
        # Standard Levy et al. weighting: U * sqrt(Sigma), then L2-normalize each word row.
        vecs = u * np.sqrt(np.maximum(svd.singular_values_, 1e-12))
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
        print(
            f"WordEmbeddings: {n_docs} docs, vocab={v_size}, dim={n_comp}, "
            f"ppmi_nnz={ppmi.nnz} in {time.perf_counter() - t0:.1f}s"
        )
        return cls(vocab=vocab, vectors=vecs, word_probs=word_probs)

    def encode_raw(self, texts: Iterable[str], *, sif_a: float = 1e-3) -> np.ndarray:
        """Compute SIF-weighted average of word embeddings for each text."""
        texts_list = list(texts)
        out = np.zeros((len(texts_list), self.dim), dtype=np.float32)
        vocab = self.vocab
        vecs = self.vectors
        weights_table = sif_a / (sif_a + self.word_probs)

        for i, txt in enumerate(texts_list):
            if not isinstance(txt, str):
                txt = "" if txt is None else str(txt)
            ids = [vocab[t] for t in tokenize(txt) if t in vocab]
            if not ids:
                continue
            idx = np.asarray(ids, dtype=np.int32)
            w = weights_table[idx]
            w_sum = float(w.sum())
            if w_sum > 0.0:
                out[i] = (w[:, None] * vecs[idx]).sum(axis=0) / w_sum
        return out


class SIFVectorizer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible SIF sentence encoder with optional PC1 removal and scaling."""

    def __init__(
        self,
        embeddings: WordEmbeddings,
        sif_a: float = 1e-3,
        remove_pc1: bool = True,
        l2_normalize: bool = True,
    ):
        self.embeddings = embeddings
        self.sif_a = sif_a
        self.remove_pc1 = remove_pc1
        self.l2_normalize = l2_normalize
        self.pc1_: np.ndarray | None = None

    def fit(self, X, y=None) -> SIFVectorizer:
        """Learn the top principal direction on training sentence embeddings if `remove_pc1`."""
        mat = self.embeddings.encode_raw(X, sif_a=self.sif_a)
        if self.remove_pc1 and len(mat) >= 2:
            svd = TruncatedSVD(n_components=1, random_state=config.SEED)
            svd.fit(mat)
            self.pc1_ = svd.components_[0].astype(np.float32)
        else:
            self.pc1_ = None
        return self

    def transform(self, X) -> np.ndarray:
        """Encode texts to SIF vectors, subtract `pc1_`, and optionally L2-normalize."""
        mat = self.embeddings.encode_raw(X, sif_a=self.sif_a)
        if self.pc1_ is not None:
            proj = mat @ self.pc1_
            mat = mat - np.outer(proj, self.pc1_)
        if self.l2_normalize:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.maximum(norms, 1e-12)
        return mat.astype(np.float32)


class DualAxisNeuralModel:
    """Dual-axis (V, A) text predictor compatible with `DualAxisTextModel`.

    Wraps per-axis sklearn pipelines (or blends of pipelines) and outputs predictions
    on EmoBank's 1-5 scale rescaled to [0, 1] by default.
    """

    def __init__(
        self,
        v_models: list[tuple[float, object]],
        a_models: list[tuple[float, object]],
        *,
        scale_to_01: bool = True,
        metadata: dict | None = None,
    ):
        self.v_models = v_models
        self.a_models = a_models
        self.scale_to_01 = scale_to_01
        self.metadata = metadata or {}

    @staticmethod
    def _predict_blend(models: list[tuple[float, object]], texts) -> np.ndarray:
        total_w = sum(w for w, _ in models)
        preds = np.zeros(len(texts), dtype=np.float64)
        for w, m in models:
            preds += (w / total_w) * np.asarray(m.predict(texts), dtype=np.float64)
        return preds

    def predict_1_5(self, texts) -> np.ndarray:
        """Predict `[V, A]` on EmoBank's original 1-5 human rating scale."""
        text_list = texts.fillna("").astype(str).tolist() if isinstance(texts, pd.Series) else [
            "" if t is None else str(t) for t in texts
        ]
        v_pred = self._predict_blend(self.v_models, text_list)
        a_pred = self._predict_blend(self.a_models, text_list)
        return np.column_stack([v_pred, a_pred])

    def predict(self, texts) -> np.ndarray:
        """Predict `[V, A]` array of shape `(n_samples, 2)` on [0, 1] (or 1-5 if `scale_to_01=False`)."""
        arr = self.predict_1_5(texts)
        if not self.scale_to_01:
            return arr
        return np.clip((arr - 1.0) / 4.0, 0.0, 1.0)


def _build_sif_ridge(emb: WordEmbeddings, *, sif_a: float, alpha: float, remove_pc1: bool = True) -> Pipeline:
    return Pipeline([
        ("sif", SIFVectorizer(emb, sif_a=sif_a, remove_pc1=remove_pc1, l2_normalize=True)),
        ("ridge", Ridge(alpha=alpha)),
    ])


def _build_concat_ridge(
    emb: WordEmbeddings, *, sif_a: float, alpha: float, sublinear_tf: bool, w_sif: float,
    punctuation: bool = False,
) -> Pipeline:
    """TF-IDF words (1-2) + chars (3-5) + weighted SIF embeddings -> Ridge.

    With `punctuation=True` the word TF-IDF keeps expressive punctuation tokens
    (`! !! ? ...` and an `__ALLCAPS__` marker, `emobank.punct_tokenize`) and five
    standardised per-sentence punctuation features (`emobank.PunctuationFeatures`)
    are appended, as in the TF-IDF teacher's punctuation option.
    """
    word_kwargs = (
        {"tokenizer": punct_tokenize, "token_pattern": None, "lowercase": False}
        if punctuation else {}
    )
    transformers: list[tuple[str, object]] = [
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=sublinear_tf,
                                  dtype=np.float32, **word_kwargs)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  sublinear_tf=sublinear_tf, dtype=np.float32)),
        ("sif", SIFVectorizer(emb, sif_a=sif_a, remove_pc1=True, l2_normalize=True)),
    ]
    weights = {"words": 1.0, "chars": 1.0, "sif": w_sif}
    if punctuation:
        transformers.append(
            ("punct", Pipeline([("extract", PunctuationFeatures()), ("scale", StandardScaler())]))
        )
        weights["punct"] = 1.0
    features = FeatureUnion(transformers, transformer_weights=weights)
    return Pipeline([("features", features), ("ridge", Ridge(alpha=alpha))])


def _build_sif_mlp(
    emb: WordEmbeddings, *, sif_a: float, hidden: tuple[int, ...], alpha: float, seed: int = config.SEED
) -> Pipeline:
    return Pipeline([
        ("sif", SIFVectorizer(emb, sif_a=sif_a, remove_pc1=True, l2_normalize=True)),
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            max_iter=200,
            random_state=seed,
        )),
    ])


def _corr_pair(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "pearson": float(pearsonr(y_true, y_pred).statistic),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


def evaluate_model(
    model: DualAxisNeuralModel | object,
    eb_split: pd.DataFrame,
    ps_df: pd.DataFrame | None = None,
) -> dict:
    """Measure Pearson and Spearman on EmoBank V/A and ParlaSent EN valence."""
    pred_eb = model.predict(eb_split["text"])
    res = {
        "emobank_V": _corr_pair(eb_split["V"].to_numpy(), pred_eb[:, 0]),
        "emobank_A": _corr_pair(eb_split["A"].to_numpy(), pred_eb[:, 1]),
    }
    if ps_df is not None:
        pred_ps = model.predict(ps_df["sentence"])[:, 0]
        res["parlasent_3"] = _corr_pair(ps_df["valence_ord"].to_numpy(), pred_ps)
        six = ps_df["valence_6"].notna().to_numpy()
        res["parlasent_6"] = _corr_pair(ps_df.loc[six, "valence_6"].to_numpy(), pred_ps[six])
    return res


def _fit_axis(pipe: Pipeline, texts, targets, sample_weight=None) -> Pipeline:
    if sample_weight is not None and "ridge" in pipe.named_steps:
        pipe.fit(texts, targets, ridge__sample_weight=sample_weight)
    else:
        pipe.fit(texts, targets)
    return pipe


def run_experiments(
    emb: WordEmbeddings,
    eb_df: pd.DataFrame,
    ps_df: pd.DataFrame,
    *,
    semeval_df: pd.DataFrame | None = None,
    semeval_weight: float = 1.0,
) -> tuple[DualAxisNeuralModel, dict]:
    """Tune (a)-(e) strictly on EmoBank dev, evaluate all on test + ParlaSent, refit winner on train+dev."""
    parts = {s: eb_df[eb_df["split"] == s].reset_index(drop=True) for s in ("train", "dev", "test")}
    tr, dev, test = parts["train"], parts["dev"], parts["test"]
    train_dev = pd.concat([tr, dev], ignore_index=True)

    # (a) Current TF-IDF + Ridge baseline (same hyperparams as hparis.emobank).
    v_tfidf = build_model(alpha=2.0, **DEFAULT_V_PARAMS).fit(tr["text"], tr["V"])
    a_tfidf = build_model(alpha=5.0, **DEFAULT_A_PARAMS).fit(tr["text"], tr["A"])
    m_tfidf = DualAxisNeuralModel([(1.0, v_tfidf)], [(1.0, a_tfidf)], scale_to_01=True)

    # (b) SIF embeddings + Ridge: tune sif_a and alpha on dev.
    best_sif = {}
    for axis in ("V", "A"):
        best_score = -1.0
        best_cfg = (1e-3, 10.0)
        for sif_a in (3e-4, 1e-3, 3e-3):
            sif_tr = SIFVectorizer(emb, sif_a=sif_a).fit(tr["text"])
            x_tr = sif_tr.transform(tr["text"])
            x_dev = sif_tr.transform(dev["text"])
            for alpha in (1.0, 3.0, 10.0, 30.0, 100.0):
                reg = Ridge(alpha=alpha).fit(x_tr, tr[axis])
                sc = float(spearmanr(dev[axis], reg.predict(x_dev)).statistic)
                if sc > best_score:
                    best_score = sc
                    best_cfg = (sif_a, alpha)
        best_sif[axis] = best_cfg
    v_sif = _build_sif_ridge(emb, sif_a=best_sif["V"][0], alpha=best_sif["V"][1]).fit(tr["text"], tr["V"])
    a_sif = _build_sif_ridge(emb, sif_a=best_sif["A"][0], alpha=best_sif["A"][1]).fit(tr["text"], tr["A"])
    m_sif = DualAxisNeuralModel([(1.0, v_sif)], [(1.0, a_sif)], scale_to_01=True)

    # (c) Concatenated TF-IDF + SIF + Ridge: precompute features once per axis, tune w_sif and alpha on dev.
    best_concat = {}
    for axis, sub_tf in (("V", True), ("A", False)):
        tfidf_union = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=sub_tf, dtype=np.float32)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                      sublinear_tf=sub_tf, dtype=np.float32)),
        ])
        x_tf_tr = tfidf_union.fit_transform(tr["text"])
        x_tf_dev = tfidf_union.transform(dev["text"])
        sif_tr_c = SIFVectorizer(emb, sif_a=best_sif[axis][0], remove_pc1=True, l2_normalize=True).fit(tr["text"])
        x_sif_tr = sparse.csr_matrix(sif_tr_c.transform(tr["text"]))
        x_sif_dev = sparse.csr_matrix(sif_tr_c.transform(dev["text"]))

        best_score = -1.0
        best_cfg = (1.0, 5.0)
        for w_sif in (0.5, 1.0, 2.0):
            x_tr_c = sparse.hstack([x_tf_tr, x_sif_tr * w_sif], format="csr")
            x_dev_c = sparse.hstack([x_tf_dev, x_sif_dev * w_sif], format="csr")
            for alpha in (2.0, 5.0, 10.0, 20.0):
                reg = Ridge(alpha=alpha).fit(x_tr_c, tr[axis])
                sc = float(spearmanr(dev[axis], reg.predict(x_dev_c)).statistic)
                if sc > best_score:
                    best_score = sc
                    best_cfg = (w_sif, alpha)
        best_concat[axis] = best_cfg
    v_concat = _build_concat_ridge(
        emb, sif_a=best_sif["V"][0], alpha=best_concat["V"][1], sublinear_tf=True, w_sif=best_concat["V"][0]
    ).fit(tr["text"], tr["V"])
    a_concat = _build_concat_ridge(
        emb, sif_a=best_sif["A"][0], alpha=best_concat["A"][1], sublinear_tf=False, w_sif=best_concat["A"][0]
    ).fit(tr["text"], tr["A"])
    m_concat = DualAxisNeuralModel([(1.0, v_concat)], [(1.0, a_concat)], scale_to_01=True)

    # (d) MLPRegressor on SIF embeddings: precompute scaled SIF features once per axis, tune on dev.
    best_mlp = {}
    for axis in ("V", "A"):
        sif_tr_m = SIFVectorizer(emb, sif_a=best_sif[axis][0], remove_pc1=True, l2_normalize=True).fit(tr["text"])
        scaler_m = StandardScaler()
        x_tr_m = scaler_m.fit_transform(sif_tr_m.transform(tr["text"]))
        x_dev_m = scaler_m.transform(sif_tr_m.transform(dev["text"]))

        best_score = -1.0
        best_cfg = ((128,), 1.0)
        for hidden in ((128,), (256, 64)):
            for alpha in (0.1, 1.0, 5.0):
                mlp = MLPRegressor(
                    hidden_layer_sizes=hidden,
                    alpha=alpha,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    max_iter=200,
                    random_state=config.SEED,
                ).fit(x_tr_m, tr[axis])
                sc = float(spearmanr(dev[axis], mlp.predict(x_dev_m)).statistic)
                if sc > best_score:
                    best_score = sc
                    best_cfg = (hidden, alpha)
        best_mlp[axis] = best_cfg
    v_mlp = _build_sif_mlp(emb, sif_a=best_sif["V"][0], hidden=best_mlp["V"][0], alpha=best_mlp["V"][1]).fit(
        tr["text"], tr["V"]
    )
    a_mlp = _build_sif_mlp(emb, sif_a=best_sif["A"][0], hidden=best_mlp["A"][0], alpha=best_mlp["A"][1]).fit(
        tr["text"], tr["A"]
    )
    m_mlp = DualAxisNeuralModel([(1.0, v_mlp)], [(1.0, a_mlp)], scale_to_01=True)

    # (e) Blend of (c) concat + (d) MLP: tune blend weight on dev.
    dev_c_v, dev_m_v = v_concat.predict(dev["text"]), v_mlp.predict(dev["text"])
    dev_c_a, dev_m_a = a_concat.predict(dev["text"]), a_mlp.predict(dev["text"])
    best_w_v = max((0.25, 0.5, 0.7, 0.85, 1.0), key=lambda w: spearmanr(dev["V"], w * dev_c_v + (1 - w) * dev_m_v).statistic)
    best_w_a = max((0.25, 0.5, 0.7, 0.85, 1.0), key=lambda w: spearmanr(dev["A"], w * dev_c_a + (1 - w) * dev_m_a).statistic)
    m_blend = DualAxisNeuralModel(
        [(best_w_v, v_concat), (1.0 - best_w_v, v_mlp)],
        [(best_w_a, a_concat), (1.0 - best_w_a, a_mlp)],
        scale_to_01=True,
    )

    candidates = {
        "a_tfidf_ridge": m_tfidf,
        "b_sif_ridge": m_sif,
        "c_concat_ridge": m_concat,
        "d_sif_mlp": m_mlp,
        "e_blend_concat_mlp": m_blend,
    }

    dev_results = {name: evaluate_model(m, dev) for name, m in candidates.items()}
    test_results = {name: evaluate_model(m, test, ps_df) for name, m in candidates.items()}

    # Optionally check SemEval-2018 V-reg addition on the final refitted model (valence only).
    v_texts = train_dev["text"]
    v_y = train_dev["V"].to_numpy()
    v_sw = None
    if semeval_df is not None and len(semeval_df) > 0 and semeval_weight > 0.0:
        v_sv = rescale_to_emobank(semeval_df["V_raw"], train_dev["V"])
        v_texts = pd.concat([train_dev["text"], semeval_df["text"]], ignore_index=True)
        v_y = np.concatenate([v_y, v_sv])
        v_sw = np.concatenate([np.ones(len(train_dev)), np.full(len(semeval_df), semeval_weight)])

    # Refit winning blend on train+dev for deployment.
    final_v_concat = _fit_axis(
        _build_concat_ridge(emb, sif_a=best_sif["V"][0], alpha=best_concat["V"][1],
                            sublinear_tf=True, w_sif=best_concat["V"][0]),
        v_texts, v_y, sample_weight=v_sw,
    )
    final_a_concat = _build_concat_ridge(
        emb, sif_a=best_sif["A"][0], alpha=best_concat["A"][1], sublinear_tf=False, w_sif=best_concat["A"][0]
    ).fit(train_dev["text"], train_dev["A"])
    final_v_mlp = _build_sif_mlp(emb, sif_a=best_sif["V"][0], hidden=best_mlp["V"][0], alpha=best_mlp["V"][1]).fit(
        train_dev["text"], train_dev["V"]
    )
    final_a_mlp = _build_sif_mlp(emb, sif_a=best_sif["A"][0], hidden=best_mlp["A"][0], alpha=best_mlp["A"][1]).fit(
        train_dev["text"], train_dev["A"]
    )

    report = {
        "tuned_params": {
            "sif": best_sif,
            "concat": best_concat,
            "mlp": {k: [list(v[0]), v[1]] for k, v in best_mlp.items()},
            "blend_weights_concat": {"V": best_w_v, "A": best_w_a},
        },
        "dev": dev_results,
        "test_and_parlasent": test_results,
    }
    final_model = DualAxisNeuralModel(
        [(best_w_v, final_v_concat), (1.0 - best_w_v, final_v_mlp)],
        [(best_w_a, final_a_concat), (1.0 - best_w_a, final_a_mlp)],
        scale_to_01=True,
        metadata={"report": report},
    )
    return final_model, report


def benchmark_10k_speeches(model_path: Path = MODEL_FILE, n_speeches: int = 10_000) -> dict:
    """Measure sentence-level inference time on `n_speeches` speeches from `sample_x_test`."""
    from hparis.data import load
    from hparis.ensemble_text import chunked_model

    bundle = joblib.load(model_path)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    df = load("sample_x_test", columns=[config.TEXT_COL], nrows=n_speeches)
    t0 = time.perf_counter()
    scores = chunked_model(model, df[config.TEXT_COL], chunk_words=1)
    elapsed = time.perf_counter() - t0
    return {
        "n_speeches": len(df),
        "seconds": round(elapsed, 2),
        "shape": list(scores.shape),
        "nan_count": int(scores.isna().sum().sum()),
        "min": float(scores.min().min()),
        "max": float(scores.max().max()),
    }


def main() -> None:
    """CLI: `train` (embeddings + dev tuning + test/ParlaSent report + save) or `benchmark`."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--max-speeches", type=int, default=200_000)
    tr.add_argument("--dim", type=int, default=300)
    tr.add_argument("--reuse-emb", action="store_true")
    tr.add_argument("--no-semeval", action="store_true")
    bm = sub.add_parser("benchmark")
    bm.add_argument("--nrows", type=int, default=10_000)
    args = p.parse_args()

    if args.cmd == "benchmark":
        print(json.dumps(benchmark_10k_speeches(n_speeches=args.nrows), indent=2))
        return

    eb_df = load_emobank()
    ps_df = load_parlasent()
    eb_train_dev = eb_df[eb_df["split"].isin(["train", "dev"])]["text"].tolist()

    if args.reuse_emb and EMB_CACHE_FILE.exists():
        emb = joblib.load(EMB_CACHE_FILE)
    else:
        def _corpus():
            return iter_english_corpus(max_speeches=args.max_speeches, extra_texts=eb_train_dev)
        emb = WordEmbeddings.fit_ppmi_svd(_corpus, dim=args.dim)
        config.MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(emb, EMB_CACHE_FILE)

    sv = None if args.no_semeval else load_semeval_vreg()
    model, report = run_experiments(emb, eb_df, ps_df, semeval_df=sv)
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "report": report}, MODEL_FILE)
    print(json.dumps(report, indent=2))
    print(f"saved -> {MODEL_FILE}")


if __name__ == "__main__":
    from hparis.emobank_neural import main as package_main

    package_main()
