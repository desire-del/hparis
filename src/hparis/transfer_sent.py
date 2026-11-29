# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Sentence- and chunk-level feature-transfer scorer for raw English speeches.

Segments raw English speeches at sentence boundaries (`chunk_words=20`, matching
`ensemble.chunk_texts`), recomputes faithful NRC VAD v2.1 + CTX + Family G `en_*` columns
per chunk, predicts in the training-sentence domain without target rescaling, and aggregates
by word-count weighted mean (`docs/FEATURE_TRANSFER.md`, `docs/TRANSFER_EXPERIMENTS.md` E25).
Wrapped by `ensemble_build.py` and called by `EnsembleScorer` (`ensemble.py`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hparis import config
from hparis.features_cols import NEGATIONS
from hparis.features_extra import EN_CUE_LISTS, extract_en_cues
from hparis.features_repro import (
    WORD_OR_PUNCT_RE,
    WORD_RE,
    VadEntry,
    _align_tokens,
    _punct_context,
    _split_lexicon,
    extract_nrc_ctx,
    load_nrc_vad,
)
from hparis.transfer import RAW_V2_COLS, TransferScorer

DEFAULT_SENT_CHUNK_WORDS = 20
_COL_IDX: dict[str, int] = {c: i for i, c in enumerate(RAW_V2_COLS)}
_WORD_TO_EN_COLS: dict[str, list[int]] = {}
for _c, _vocab in EN_CUE_LISTS.items():
    _ci = _COL_IDX[_c]
    for _w in _vocab:
        _WORD_TO_EN_COLS.setdefault(_w, []).append(_ci)
_DEFAULTS: np.ndarray = np.zeros(len(RAW_V2_COLS), dtype=float)
for _ax in ("V", "A", "D"):
    for _st in ("mean", "median", "q10"):
        _DEFAULTS[_COL_IDX[f"nrc_{_ax}_{_st}"]] = 0.5
for _col in ("ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
             "ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean"):
    _DEFAULTS[_COL_IDX[_col]] = 0.5


def _axis_stats(vals: list[float]) -> tuple[float, float, float, float, float, float, float]:
    """Compute (mean, std, median, q10, frac<0.4, frac>0.6, mean|x-0.5|) matching numpy."""
    n = len(vals)
    inv = 1.0 / n
    mean = sum(vals) * inv
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) * inv)
    s = sorted(vals)
    mid = (n - 1) * 0.5
    lo_m = int(mid)
    med = s[lo_m] + (mid - lo_m) * (s[min(lo_m + 1, n - 1)] - s[lo_m])
    p10 = (n - 1) * 0.1
    lo10 = int(p10)
    q10 = s[lo10] + (p10 - lo10) * (s[min(lo10 + 1, n - 1)] - s[lo10])
    n_lo = n_hi = 0
    abs_dev = 0.0
    for x in vals:
        if x < 0.40:
            n_lo += 1
        elif x > 0.60:
            n_hi += 1
        abs_dev += abs(x - 0.5)
    return mean, std, med, q10, n_lo * inv, n_hi * inv, abs_dev * inv


def _extract_v2_row(
    text: object, uni: dict[str, VadEntry], mwe: dict[tuple[str, ...], VadEntry],
    max_n: int, mwe_first: frozenset[str] | None = None,
) -> np.ndarray:
    """Compute the 44 `RAW_V2_COLS` features for one English chunk (exact match to repro)."""
    row = _DEFAULTS.copy()
    s = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    sl = s.lower()
    toks = WORD_RE.findall(sl)
    n_tok = len(toks)

    if "?" in s:
        n_ch = len(s)
        q_tot = q_last = 0
        pos = s.find("?")
        while pos != -1:
            q_tot += 1
            if pos / n_ch >= 0.75:
                q_last += 1
            pos = s.find("?", pos + 1)
        row[_COL_IDX["en_question_last_quarter"]] = q_last / q_tot

    if n_tok == 0:
        return row

    inv_w = 1.0 / n_tok
    for w in toks:
        cols = _WORD_TO_EN_COLS.get(w)
        if cols is not None:
            for ci in cols:
                row[ci] += inv_w

    aligned = _align_tokens(toks, uni, mwe, max_n, mwe_first)
    hits = [e for e in aligned if e is not None]
    nh = len(hits)
    if nh > 0:
        vs = [e[0] for e in hits]
        as_ = [e[1] for e in hits]
        ds = [e[2] for e in hits]
        inv_nh = 1.0 / nh

        row[0:7] = _axis_stats(vs)
        row[7:14] = _axis_stats(as_)
        row[14:21] = _axis_stats(ds)

        nha = pha = exn = exp = aneg_c = apos_c = 0
        aneg_s = apos_s = mag_s = 0.0
        for vx, ax_ in zip(vs, as_):
            ha = ax_ > 0.6
            if vx < 0.4:
                aneg_s += ax_
                aneg_c += 1
                if vx < 0.3:
                    exn += 1
                if ha:
                    nha += 1
            elif vx > 0.6:
                apos_s += ax_
                apos_c += 1
                if vx > 0.7:
                    exp += 1
                if ha:
                    pha += 1
            mag_s += math.hypot(vx - 0.5, ax_ - 0.5)

        row[_COL_IDX["ctx_negative_high_arousal_fraction"]] = nha * inv_nh
        row[_COL_IDX["ctx_positive_high_arousal_fraction"]] = pha * inv_nh
        row[_COL_IDX["ctx_extreme_negative_fraction"]] = exn * inv_nh
        row[_COL_IDX["ctx_extreme_positive_fraction"]] = exp * inv_nh
        row[_COL_IDX["ctx_high_arousal_fraction"]] = row[_COL_IDX["nrc_A_fraction_above_060"]]
        if aneg_c:
            row[_COL_IDX["ctx_arousal_mean_negative"]] = aneg_s / aneg_c
        if apos_c:
            row[_COL_IDX["ctx_arousal_mean_positive"]] = apos_s / apos_c
        row[_COL_IDX["ctx_lexical_emotional_magnitude_mean"]] = mag_s * inv_nh

        if nh >= 2:
            inv_d = 1.0 / (nh - 1)
            row[_COL_IDX["ctx_valence_abs_adjacent_change"]] = sum(abs(vs[k + 1] - vs[k]) for k in range(nh - 1)) * inv_d
            row[_COL_IDX["ctx_arousal_abs_adjacent_change"]] = sum(abs(as_[k + 1] - as_[k]) for k in range(nh - 1)) * inv_d

        neg_end = -1
        neg_h = neg_p = neg_n = 0
        for i, t in enumerate(toks):
            if i <= neg_end:
                e = aligned[i]
                if e is not None:
                    neg_h += 1
                    if e[0] > 0.6:
                        neg_p += 1
                    elif e[0] < 0.4:
                        neg_n += 1
            if t in NEGATIONS and i + 4 > neg_end:
                neg_end = i + 4
        row[_COL_IDX["ctx_negation_scope_hit_fraction"]] = neg_h * inv_nh
        row[_COL_IDX["ctx_negation_scope_positive_fraction"]] = neg_p * inv_nh
        row[_COL_IDX["ctx_negation_scope_negative_fraction"]] = neg_n * inv_nh

    if "!" in sl or "?" in sl:
        exc_a, que_v = _punct_context(WORD_OR_PUNCT_RE.findall(sl), aligned)
        row[_COL_IDX["ctx_before_exclamation_arousal_mean"]] = exc_a
        row[_COL_IDX["ctx_after_question_valence_mean"]] = que_v
    return row


def extract_transfer_v2_fast(
    texts: pd.Series | list[str], uni: dict[str, VadEntry],
    mwe: dict[tuple[str, ...], VadEntry], max_n: int,
) -> pd.DataFrame:
    """Fast exact extraction of `RAW_V2_COLS` for English sentence/chunk scoring."""
    if len(texts) == 0:
        mat = np.empty((0, len(RAW_V2_COLS)), dtype=float)
    else:
        mwe_first = frozenset(k[0] for k in mwe)
        mat = np.vstack([_extract_v2_row(t, uni, mwe, max_n, mwe_first) for t in texts])
    index = texts.index if isinstance(texts, pd.Series) else None
    return pd.DataFrame(mat, index=index, columns=RAW_V2_COLS)


@dataclass
class TransferSentenceScorer:
    """Self-contained sentence/chunk-level wrapper around a fitted `TransferScorer`."""

    scorer: TransferScorer
    chunk_words: int = DEFAULT_SENT_CHUNK_WORDS
    uni: dict[str, VadEntry] = field(default_factory=dict)
    mwe: dict[tuple[str, ...], VadEntry] = field(default_factory=dict)
    max_n: int = 1

    @classmethod
    def from_transfer(
        cls, scorer: TransferScorer, chunk_words: int = DEFAULT_SENT_CHUNK_WORDS,
        vad: dict[str, VadEntry] | None = None,
    ) -> TransferSentenceScorer:
        """Build a self-contained sentence transfer scorer using `scorer`'s training scalers."""
        # Clear target_scalers: chunk predictions stay in EmoBank's sentence domain before meta.
        sent_scorer = copy.copy(scorer)
        sent_scorer.target_scalers = None
        lex = load_nrc_vad(version=scorer.lexicon_version) if vad is None else vad
        uni, mwe, max_n = _split_lexicon(lex)
        return cls(scorer=sent_scorer, chunk_words=chunk_words, uni=uni, mwe=mwe, max_n=max_n)

    def _extract_features(self, texts: pd.Series) -> pd.DataFrame:
        """Extract chunk features using the fast V2 path when all required columns are covered."""
        if set(self.scorer.feature_cols).issubset(_COL_IDX):
            return extract_transfer_v2_fast(texts, self.uni, self.mwe, self.max_n)
        vad = {**self.uni, **{" ".join(k): v for k, v in self.mwe.items()}}
        return pd.concat([extract_nrc_ctx(texts, vad=vad), extract_en_cues(texts)], axis=1)

    def predict_texts(self, texts: pd.Series) -> pd.DataFrame:
        """Score raw English texts chunk-by-chunk and aggregate by word-count weighted mean."""
        from hparis.ensemble import chunk_texts, weighted_by_doc

        if len(texts) == 0:
            return pd.DataFrame(columns=config.TARGETS, index=texts.index, dtype=float)
        chunks = chunk_texts(texts, self.chunk_words)
        codes, uniques = pd.factorize(chunks["text"], sort=False)
        dedup = len(uniques) < len(chunks)
        feats = self._extract_features(pd.Series(uniques) if dedup else chunks["text"])
        orig_ts = self.scorer.target_scalers
        self.scorer.target_scalers = None
        try:
            pred = self.scorer.predict(feats)
        finally:
            self.scorer.target_scalers = orig_ts
        # Score sentence chunks (~20 words) and weight by word count to mirror target construction.
        return pd.DataFrame(
            {t: weighted_by_doc(chunks, pred[t].to_numpy()[codes] if dedup else pred[t], chunks["n_words"])
             for t in config.TARGETS}
        ).reindex(texts.index)
