# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reproduce contest `nrc_*` (family B) and `ctx_*` (family H) features from raw English text.

Recipes follow `data/raw/Features_dictionary_EN_FR.xlsx` using the local NRC VAD v1 lexicon
(Mohammad 2018, 19,971 English words, 0-1 scale). Used to compute contest-aligned features on
human-annotated English corpora (EmoBank, ParlaSent) for feature-transfer training.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config

NRC_VAD_FILE = config.ROOT / "data" / "external" / "nrc_vad" / "NRC-VAD-Lexicon.txt"

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[!?]")

NEGATIONS = frozenset({
    "no", "not", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor",
    "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "wouldn't", "couldn't",
    "shouldn't", "mustn't", "needn't", "shan't", "ain't", "without", "hardly",
    "scarcely", "barely",
})

INTENSIFIERS = frozenset({
    "very", "extremely", "highly", "deeply", "strongly", "totally", "completely",
    "absolutely", "really", "truly", "so", "too", "quite", "particularly",
    "especially", "utterly", "entirely", "greatly", "heavily", "severely",
    "seriously", "hugely", "enormously", "immensely", "incredibly", "remarkably",
    "profoundly", "vastly", "tremendously", "extraordinarily", "fundamentally",
    "dramatically", "significantly", "substantially", "overwhelmingly", "deep",
    "fully", "wholly", "thoroughly", "exceptionally", "exceedingly", "awfully",
    "terribly", "intensely", "urgently", "desperately", "far", "much",
})

_AXIS_STATS = (
    "mean", "std", "min", "max", "median", "q10", "q90",
    "fraction_below_040", "fraction_above_060", "mean_abs_neutral",
)
NRC_COLS: list[str] = ["nrc_hit_count_log", "nrc_word_coverage"] + [
    f"nrc_{ax}_{stat}" for ax in ("V", "A", "D") for stat in _AXIS_STATS
]
CTX_COLS: list[str] = [
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    "ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction",
    "ctx_high_arousal_fraction", "ctx_valence_std_high_arousal",
    "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
    "ctx_valence_abs_neutral_q90", "ctx_arousal_abs_neutral_q90",
    "ctx_lexical_emotional_magnitude_mean",
    "ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
    "ctx_emotional_run_mean", "ctx_emotional_run_max",
    "ctx_emotional_word_density_first_third", "ctx_emotional_word_density_last_third",
    "ctx_emotional_first_last_gap",
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_positive_fraction",
    "ctx_negation_scope_negative_fraction", "ctx_negation_scope_valence_mean",
    "ctx_negation_scope_arousal_mean",
    "ctx_intensifier_scope_hit_fraction", "ctx_intensifier_scope_magnitude_mean",
    "ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean",
    "ctx_mixed_valence_local_fraction",
]
NRC_CTX_NOLEN_COLS: list[str] = [
    c for c in NRC_COLS + CTX_COLS if c not in ("nrc_hit_count_log", "nrc_word_coverage")
]
NRC_R75_COLS: list[str] = [
    "nrc_V_mean", "nrc_V_std", "nrc_V_min", "nrc_V_max", "nrc_V_q90", "nrc_V_fraction_below_040",
    "nrc_A_mean", "nrc_A_min", "nrc_A_max", "nrc_A_fraction_above_060",
    "nrc_D_mean", "nrc_D_std", "nrc_D_min", "nrc_D_max", "nrc_D_q90",
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    "ctx_extreme_negative_fraction", "ctx_high_arousal_fraction",
    "ctx_valence_std_high_arousal", "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
    "ctx_valence_abs_neutral_q90", "ctx_negation_scope_hit_fraction",
    "ctx_negation_scope_negative_fraction", "ctx_before_exclamation_arousal_mean",
    "ctx_after_question_valence_mean",
]
NRC_21_COLS: list[str] = [c for c in NRC_R75_COLS if not c.endswith(("_min", "_max"))]


def load_nrc_vad(path: Path = NRC_VAD_FILE) -> dict[str, tuple[float, float, float]]:
    """Load tab-separated NRC VAD lexicon (`word\\tV\\tA\\tD`, no header, 0-1 scale)."""
    vad: dict[str, tuple[float, float, float]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 4:
                vad[parts[0].lower()] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return vad


def _axis_summary(arr: np.ndarray, prefix: str, out: dict[str, float]) -> None:
    """Fill the 10 NRC summary statistics for one axis."""
    out[f"{prefix}_mean"] = float(np.mean(arr))
    out[f"{prefix}_std"] = float(np.std(arr, ddof=0))
    out[f"{prefix}_min"] = float(np.min(arr))
    out[f"{prefix}_max"] = float(np.max(arr))
    out[f"{prefix}_median"] = float(np.median(arr))
    out[f"{prefix}_q10"] = float(np.quantile(arr, 0.10))
    out[f"{prefix}_q90"] = float(np.quantile(arr, 0.90))
    out[f"{prefix}_fraction_below_040"] = float(np.mean(arr < 0.40))
    out[f"{prefix}_fraction_above_060"] = float(np.mean(arr > 0.60))
    out[f"{prefix}_mean_abs_neutral"] = float(np.mean(np.abs(arr - 0.5)))


def _punct_context(seq: list[str], vad: dict[str, tuple[float, float, float]]) -> tuple[float, float]:
    """Mean arousal within 5 words before `!` and mean valence within 5 words after `?`."""
    excl_a: list[float] = []
    quest_v: list[float] = []
    n_seq = len(seq)
    for i, tok in enumerate(seq):
        if tok == "!":
            cnt, j = 0, i - 1
            while j >= 0 and cnt < 5:
                if seq[j] not in ("!", "?"):
                    cnt += 1
                    entry = vad.get(seq[j])
                    if entry is not None:
                        excl_a.append(entry[1])
                j -= 1
        elif tok == "?":
            cnt, j = 0, i + 1
            while j < n_seq and cnt < 5:
                if seq[j] not in ("!", "?"):
                    cnt += 1
                    entry = vad.get(seq[j])
                    if entry is not None:
                        quest_v.append(entry[0])
                j += 1
    return (float(np.mean(excl_a)) if excl_a else 0.5,
            float(np.mean(quest_v)) if quest_v else 0.5)


def _extract_one(text: str, vad: dict[str, tuple[float, float, float]]) -> dict[str, float]:
    """Compute all 60 `nrc_*` and `ctx_*` features for a single English text."""
    s = "" if pd.isna(text) else str(text)
    toks = WORD_RE.findall(s.lower())
    n_tok = len(toks)
    hits = [vad[t] for t in toks if t in vad]
    nh = len(hits)
    row: dict[str, float] = {
        "nrc_hit_count_log": float(np.log1p(nh)),
        "nrc_word_coverage": nh / max(n_tok, 1),
    }
    if nh > 0:
        arr = np.asarray(hits, dtype=float)
        v, a, d = arr[:, 0], arr[:, 1], arr[:, 2]
        for ax, vec in (("V", v), ("A", a), ("D", d)):
            _axis_summary(vec, f"nrc_{ax}", row)
        high_a, neg, pos = a > 0.6, v < 0.4, v > 0.6
        abs_v, abs_a = np.abs(v - 0.5), np.abs(a - 0.5)
        row["ctx_negative_high_arousal_fraction"] = float(np.mean(neg & high_a))
        row["ctx_positive_high_arousal_fraction"] = float(np.mean(pos & high_a))
        row["ctx_extreme_negative_fraction"] = float(np.mean(v < 0.3))
        row["ctx_extreme_positive_fraction"] = float(np.mean(v > 0.7))
        row["ctx_high_arousal_fraction"] = float(np.mean(high_a))
        row["ctx_valence_std_high_arousal"] = float(np.std(v[high_a], ddof=0)) if high_a.any() else 0.0
        row["ctx_arousal_mean_negative"] = float(np.mean(a[neg])) if neg.any() else 0.5
        row["ctx_arousal_mean_positive"] = float(np.mean(a[pos])) if pos.any() else 0.5
        row["ctx_valence_abs_neutral_q90"] = float(np.quantile(abs_v, 0.90))
        row["ctx_arousal_abs_neutral_q90"] = float(np.quantile(abs_a, 0.90))
        row["ctx_lexical_emotional_magnitude_mean"] = float(np.mean(np.hypot(abs_v, abs_a)))
        row["ctx_valence_abs_adjacent_change"] = float(np.mean(np.abs(np.diff(v)))) if nh >= 2 else 0.0
        row["ctx_arousal_abs_adjacent_change"] = float(np.mean(np.abs(np.diff(a)))) if nh >= 2 else 0.0
    else:
        for ax in ("V", "A", "D"):
            for st in ("mean", "min", "max", "median", "q10", "q90"):
                row[f"nrc_{ax}_{st}"] = 0.5
            for st in ("std", "fraction_below_040", "fraction_above_060", "mean_abs_neutral"):
                row[f"nrc_{ax}_{st}"] = 0.0
        for col in CTX_COLS[:13]:
            row[col] = 0.5 if col in ("ctx_arousal_mean_negative", "ctx_arousal_mean_positive") else 0.0

    runs, cur = [], 0
    for t in toks:
        entry = vad.get(t)
        if entry is not None and abs(entry[0] - 0.5) > 0.10:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    row["ctx_emotional_run_mean"] = float(np.mean(runs)) if runs else 0.0
    row["ctx_emotional_run_max"] = float(max(runs)) if runs else 0.0

    k = max(n_tok // 3, 1)
    first_slice, last_slice = toks[:k], (toks[-k:] if n_tok > 0 else [])
    d_first = sum(1 for t in first_slice if t in vad and abs(vad[t][0] - 0.5) > 0.10) / max(len(first_slice), 1)
    d_last = sum(1 for t in last_slice if t in vad and abs(vad[t][0] - 0.5) > 0.10) / max(len(last_slice), 1)
    row["ctx_emotional_word_density_first_third"] = float(d_first)
    row["ctx_emotional_word_density_last_third"] = float(d_last)
    row["ctx_emotional_first_last_gap"] = float(d_last - d_first)

    neg_mask = np.zeros(n_tok, dtype=bool)
    int_mask = np.zeros(n_tok, dtype=bool)
    for i, t in enumerate(toks):
        if t in NEGATIONS:
            neg_mask[i + 1 : min(i + 5, n_tok)] = True
        if t in INTENSIFIERS:
            int_mask[i + 1 : min(i + 4, n_tok)] = True
    neg_v, neg_a, int_mag = [], [], []
    for i, t in enumerate(toks):
        entry = vad.get(t)
        if entry is not None:
            if neg_mask[i]:
                neg_v.append(entry[0])
                neg_a.append(entry[1])
            if int_mask[i]:
                int_mag.append(abs(entry[0] - 0.5))
    denom = max(nh, 1)
    row["ctx_negation_scope_hit_fraction"] = len(neg_v) / denom
    row["ctx_negation_scope_positive_fraction"] = sum(1 for x in neg_v if x > 0.6) / denom
    row["ctx_negation_scope_negative_fraction"] = sum(1 for x in neg_v if x < 0.4) / denom
    row["ctx_negation_scope_valence_mean"] = float(np.mean(neg_v)) if neg_v else 0.5
    row["ctx_negation_scope_arousal_mean"] = float(np.mean(neg_a)) if neg_a else 0.5
    row["ctx_intensifier_scope_hit_fraction"] = len(int_mag) / denom
    row["ctx_intensifier_scope_magnitude_mean"] = float(np.mean(int_mag)) if int_mag else 0.0

    excl_a, quest_v = _punct_context(WORD_OR_PUNCT_RE.findall(s.lower()), vad)
    row["ctx_before_exclamation_arousal_mean"] = excl_a
    row["ctx_after_question_valence_mean"] = quest_v

    adj_pairs, mixed_pairs = 0, 0
    for i in range(n_tok - 1):
        e1, e2 = vad.get(toks[i]), vad.get(toks[i + 1])
        if e1 is not None and e2 is not None:
            adj_pairs += 1
            if (e1[0] < 0.4 and e2[0] > 0.6) or (e1[0] > 0.6 and e2[0] < 0.4):
                mixed_pairs += 1
    row["ctx_mixed_valence_local_fraction"] = mixed_pairs / adj_pairs if adj_pairs > 0 else 0.0
    return row


def extract_nrc_ctx(
    texts: pd.Series | list[str],
    vad: dict[str, tuple[float, float, float]] | None = None,
) -> pd.DataFrame:
    """Compute all 60 `nrc_*` and `ctx_*` columns for an iterable of English texts."""
    lex = load_nrc_vad() if vad is None else vad
    index = texts.index if isinstance(texts, pd.Series) else None
    rows = [_extract_one(t, lex) for t in texts]
    return pd.DataFrame(rows, index=index, columns=NRC_COLS + CTX_COLS)
