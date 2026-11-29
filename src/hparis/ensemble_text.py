# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Text segmentation, debiased arousal peaks, language routing and combination for `EnsembleScorer`.

Splits speeches into sentence-aligned chunks (`chunk_texts`, `chunk_words=1` for sentence
level), debiases `nrc_peak` / `lex_peak` against speech length (`docs/SHORT_SPEECHES.md`),
and combines components via `MetaStack`, `FrenchBridge`, and the 25 % `fr_nrc` French blend
(`docs/V6_EXPERIMENTS.md`, `docs/METHOD_V6.md`). Used by `ensemble.py`, `meta_fit.py`,
and `robustness.py`.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from hparis import config
from hparis.benchmarks import LexiconScorer, tokenize
from hparis.lexicon import AXES, NEEDED_COLS, nrc_hits

ENGLISH = {"uk_commons", "us_congress"}
FRENCH = {"assemblee", "senat"}
AXIS_NAMES = {config.TARGETS[0]: "valence", config.TARGETS[1]: "arousal"}
COLUMNS = [config.ID_COL, config.TEXT_COL, *NEEDED_COLS]
# Source families for `family_weighting`: components reading the same input share their errors
# (e.g. nrc, nrc_peak and transfer all read the NRC columns), so inter-component agreement
# overstates their reliability. One vote per family avoids counting NRC three times
# (multitrait-multimethod logic: Campbell and Fiske, 1959).
FAMILIES = {
    "nrc": "nrc", "nrc_peak": "nrc", "transfer": "nrc", "transfer_sent": "nrc",
    "emobank": "text_model", "vader": "text_model", "warriner": "word_norms",
    "lex_peak": "word_norms", "fan": "word_norms", "intensity": "text_model",
}
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
PEAK_SHARE = 0.15   # share of the most activating words used for raw `lex_peak`
PEAK_TOP_K = 3      # fixed top-k words used for order-statistic-debiased `lex_peak`
NRC_PEAK_Z = 1.28   # about the 90th percentile of a normal distribution


def chunk_texts(texts: pd.Series, chunk_words: int) -> pd.DataFrame:
    """Split each text into chunks of about `chunk_words` words at sentence ends.

    Returns one row per chunk: `doc` (index label of the text), `text`, `n_words`.
    `chunk_words <= 0` keeps one chunk per text.
    """
    rows = []
    split_fn = SENTENCE_END.split
    for doc, text in texts.items():
        s_txt = str(text)
        sentences = [s for s in split_fn(s_txt) if s]
        if chunk_words <= 0 or not sentences:
            rows.append((doc, s_txt, max(len(s_txt.split()), 1)))
            continue
        if chunk_words == 1:
            rows.extend((doc, s, len(s.split())) for s in sentences)
            continue
        buffer, count = [], 0
        for sentence in sentences:
            buffer.append(sentence)
            count += len(sentence.split())
            if count >= chunk_words:
                rows.append((doc, " ".join(buffer), count))
                buffer, count = [], 0
        if buffer:
            rows.append((doc, " ".join(buffer), max(count, 1)))
    return pd.DataFrame(rows, columns=["doc", "text", "n_words"])

def weighted_by_doc(chunks: pd.DataFrame, values: pd.Series, weights: pd.Series) -> pd.Series:
    """Per-document mean of chunk values weighted by `weights` (NaN when total weight is 0)."""
    values = pd.Series(np.asarray(values, dtype=float), index=chunks.index)
    w = pd.Series(np.asarray(weights, dtype=float), index=chunks.index).where(values.notna(), 0.0)
    num = (values.fillna(0.0) * w).groupby(chunks["doc"]).sum()
    den = w.groupby(chunks["doc"]).sum()
    return (num / den).where(den > 0)


@lru_cache(maxsize=4096)
def _expected_top_z(m: int, k: int) -> float:
    """Expected mean of the top `k` standard normal order statistics out of `m` (Blom)."""
    idx = np.arange(m - k + 1, m + 1, dtype=float)
    return float(norm.ppf((idx - 0.375) / (m + 0.25)).mean())

def _within_speech_std(scorer: LexiconScorer, texts: pd.Series) -> float:
    """Mean within-speech word arousal std across speeches with at least 2 matched words."""
    table, stds = scorer.norms["arousal"], []
    for text in texts.fillna(""):
        vals = [table[tok] for tok in tokenize(text) if tok in table]
        if len(vals) >= 2:
            stds.append(float(np.std(vals, ddof=1)))
    return float(np.mean(stds)) if stds else 0.0

def _unbias_nrc_std(std: np.ndarray, hits: np.ndarray, fallback: float) -> np.ndarray:
    """Unbias ddof=0 sample std via sqrt(n/(n-1)) / c4(n) for hits >= 2."""
    n = np.maximum(hits, 2.0)
    c4 = 1.0 - 1.0 / (4.0 * n) - 7.0 / (32.0 * n**2)
    return np.where(hits >= 2, std * np.sqrt(n / (n - 1.0)) / c4, fallback)


def _fit_nrc_std_eb(df: pd.DataFrame) -> tuple[float, float]:
    """Method-of-moments empirical-Bayes (mu_std, k_std) for NRC arousal within-speech std."""
    _, std_col = AXES[config.TARGETS[1]]
    hits = nrc_hits(df)
    mask = hits >= 2
    if not mask.any():
        return 0.0, 0.0
    n2 = hits[mask]
    s_unb = _unbias_nrc_std(df.loc[mask, std_col].to_numpy(dtype=float), n2, 0.0)
    mu_s = float(np.mean(s_unb))
    obs_var = float(np.var(s_unb))
    if obs_var <= 0.0:
        return mu_s, 0.0
    noise_var = float(np.mean((mu_s**2) / (2.0 * (n2 - 1.0))))
    tau2 = max(obs_var - noise_var, 0.05 * obs_var)
    return mu_s, float((mu_s**2 / 2.0) / tau2)


def lexicon_peak(scorer: LexiconScorer, texts: pd.Series, share: float = PEAK_SHARE,
                 top_k: int | None = None, within_std: float = 0.0) -> pd.Series:
    """Mean arousal of the most activating matched words of each text (NaN if none).

    When `top_k` is given, takes the `min(m, top_k)` highest words instead of `share * m`.
    When `within_std > 0`, subtracts `within_std * E[mean of top-k Z_(i:m)]` so the score
    does not inflate mechanically with the number of matched words `m`.
    """
    table = scorer.norms["arousal"]
    out = []
    for text in texts.fillna(""):
        values = np.sort([table[tok] for tok in tokenize(text) if tok in table])[::-1]
        m = len(values)
        if not m:
            out.append(np.nan)
            continue
        k = min(m, top_k) if top_k is not None else max(1, int(np.ceil(share * m)))
        val = float(values[:k].mean())
        if within_std > 0.0:
            val -= within_std * _expected_top_z(m, k)
        out.append(val)
    return pd.Series(out, index=texts.index)


def _language(df: pd.DataFrame) -> pd.Series:
    """'en', 'fr' or 'other' from the parliament (Italy has no `source` column)."""
    if "source" not in df.columns:
        return pd.Series("other", index=df.index)
    src = df["source"].astype(str)
    return pd.Series(np.select([src.isin(ENGLISH), src.isin(FRENCH)], ["en", "fr"], "other"),
                     index=df.index)


def compute_arousal_peaks(
    df: pd.DataFrame, text: pd.Series, lang: pd.Series, warriner: LexiconScorer | None,
    fan: LexiconScorer | None, peak_params: dict, debias_peaks: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute `nrc_peak` and `lex_peak` DataFrames (arousal column populated, valence NaN)."""
    arousal = config.TARGETS[1]
    mean_col, std_col = AXES[arousal]
    empty = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
    nrc_peak, lex_peak = empty.copy(), empty.copy()
    if debias_peaks and "nrc_mu_std" in peak_params:
        mu_s, k_s = peak_params["nrc_mu_std"], peak_params["nrc_k_std"]
        hits = nrc_hits(df)
        s_unb = _unbias_nrc_std(df[std_col].to_numpy(dtype=float), hits, mu_s)
        w = np.maximum(hits - 1.0, 0.0)
        shrunk_std = (w * s_unb + k_s * mu_s) / (w + k_s) if k_s > 0.0 else s_unb
        nrc_peak[arousal] = df[mean_col].to_numpy(dtype=float) + NRC_PEAK_Z * shrunk_std
    else:
        nrc_peak[arousal] = df[mean_col] + NRC_PEAK_Z * df[std_col]
    top_k = PEAK_TOP_K if debias_peaks else None
    en, fr = lang == "en", lang == "fr"
    if en.any():
        sig_en = peak_params.get("warriner_std", 0.0) if debias_peaks else 0.0
        lex_peak.loc[en, arousal] = lexicon_peak(warriner, text[en], top_k=top_k, within_std=sig_en)
    if fr.any():
        sig_fr = peak_params.get("fan_std", 0.0) if debias_peaks else 0.0
        lex_peak.loc[fr, arousal] = lexicon_peak(fan, text[fr], top_k=top_k, within_std=sig_fr)
    return nrc_peak, lex_peak

def combine_scores(
    z_by_target: dict[str, pd.DataFrame], comps: dict[str, pd.DataFrame],
    lang: pd.Series | None, meta: object, arousal_teacher_mix: float = 0.0,
    fr_nrc_weight: float = 0.0, family_weighting: bool = False,
) -> dict[str, pd.Series]:
    """Combine standardised component DataFrames via MetaStack or equal/family mean."""
    if meta is not None and lang is not None:
        # Prefer sentence-level EN transfer (`transfer_sent`) when available over speech-level.
        for z in z_by_target.values():
            if "transfer_sent" in z.columns:
                z["transfer"] = z.get("transfer", pd.Series(np.nan, index=z.index)).fillna(z["transfer_sent"])
        combined = meta.predict(z_by_target, lang)
        arousal = config.TARGETS[1]
        if arousal_teacher_mix > 0.0 and "emobank" in z_by_target[arousal].columns:
            teacher, meta_a = z_by_target[arousal]["emobank"], combined[arousal]
            has = teacher.notna()
            if has.any():
                m_sd = float(meta_a[has].std()) or 1.0
                t_sd = float(teacher[has].std()) or 1.0
                mixed = (1.0 - arousal_teacher_mix) * meta_a / m_sd + arousal_teacher_mix * teacher / t_sd
                combined[arousal] = meta_a.where(~has, mixed * m_sd)
        if "bridge" in comps:
            # Override MetaStack on FR/IT with FrenchBridge; then blend 25% original-text fr_nrc.
            for t in config.TARGETS:
                b = comps["bridge"][t]
                combined[t] = combined[t].where(b.isna(), b)
        if fr_nrc_weight > 0.0:
            is_fr = (lang == "fr").to_numpy()
            for t, z in z_by_target.items():
                if "fr_nrc" in z.columns:
                    zf = z["fr_nrc"].to_numpy(dtype=float)
                    blend = is_fr & np.isfinite(zf)
                    vals = combined[t].to_numpy(dtype=float).copy()
                    vals[blend] = (1.0 - fr_nrc_weight) * vals[blend] + fr_nrc_weight * zf[blend]
                    combined[t] = pd.Series(vals, index=z.index)
        return combined
    out = {}
    for t, z in z_by_target.items():
        if family_weighting:
            z = z.T.groupby(lambda n: FAMILIES.get(n, n)).mean().T
        out[t] = z.mean(axis=1, skipna=True)
    return out


def chunked_model(model: object, text: pd.Series, chunk_words: int) -> pd.DataFrame:
    """Score `text` on chunks with `model`, length-weighted back to one score per speech."""
    chunks = chunk_texts(text, chunk_words)
    codes, uniques = pd.factorize(chunks["text"], sort=False)
    pred = (np.asarray(model.predict(pd.Series(uniques)))[codes]
            if len(uniques) < len(chunks) else np.asarray(model.predict(chunks["text"])))
    return pd.DataFrame({t: weighted_by_doc(chunks, pred[:, i], chunks["n_words"])
                         for i, t in enumerate(config.TARGETS)}).reindex(text.index)


def chunked_lexicon(scorer: LexiconScorer, text: pd.Series, chunk_words: int) -> pd.DataFrame:
    """Score `text` with `scorer` on chunks; chunks without matched words get no weight."""
    chunks = chunk_texts(text, chunk_words)
    s = scorer.score(chunks["text"])
    weight = chunks["n_words"] * (s["coverage"] > 0)
    return pd.DataFrame({t: weighted_by_doc(chunks, s[axis], weight)
                         for t, axis in AXIS_NAMES.items()}).reindex(text.index)

def chunked_vader(vader: object, text: pd.Series, chunk_words: int) -> pd.DataFrame:
    """Score `text` with VADER on sentences, length-weighted back to one score per speech."""
    chunks = chunk_texts(text, chunk_words)
    s = vader.score_sentences(chunks["text"])
    return pd.DataFrame({t: weighted_by_doc(chunks, s[axis], chunks["n_words"])
                         for t, axis in AXIS_NAMES.items()}).reindex(text.index)
