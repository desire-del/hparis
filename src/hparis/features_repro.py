# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reproduce contest `nrc_*` (family B) and `ctx_*` (family H) features from raw English text.

Default lexicon: NRC VAD v2.1 full (unigrams + MWE, Mohammad 2025), rescaled from [-1, 1]
to [0, 1] via `(x + 1) / 2` with greedy longest-match alignment (`docs/FEATURE_TRANSFER.md`:
median `r = 0.9987` across 46/60 columns vs `0/60` with v1). Called by `transfer_fit.py`
and `transfer_sent.py` so human-corpus training features match contest columns.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config
from hparis.features_cols import (
    CTX_COLS,
    INTENSIFIERS,
    NEGATIONS,
    NRC_21_COLS,
    NRC_COLS,
    NRC_CTX_NOLEN_COLS,
    NRC_R75_COLS,
    NRC_R95_CLEAN_COLS,
    NRC_R95_COLS,
    NRC_R95_NOQ90_COLS,
)

__all__ = [
    "CTX_COLS", "DEFAULT_NRC_VERSION", "NRC_21_COLS", "NRC_COLS", "NRC_CTX_NOLEN_COLS",
    "NRC_R75_COLS", "NRC_R95_CLEAN_COLS", "NRC_R95_COLS", "NRC_R95_NOQ90_COLS",
    "NRC_VAD_FILE", "NRC_VAD_FILES", "extract_nrc_ctx", "load_nrc_vad",
]

NRC_VAD_DIR = config.ROOT / "data" / "external" / "nrc_vad"
NRC_VAD_FILES: dict[str, Path] = {
    "v2.1": NRC_VAD_DIR / "NRC-VAD-Lexicon-v2.1.txt",
    "v2.1_unigrams": NRC_VAD_DIR / "unigrams-NRC-VAD-Lexicon-v2.1.txt",
    "v1": NRC_VAD_DIR / "NRC-VAD-Lexicon.txt",
}
DEFAULT_NRC_VERSION = "v2.1"
NRC_VAD_FILE = NRC_VAD_FILES[DEFAULT_NRC_VERSION]

WORD_RE = re.compile(r"[A-Za-z]+")
WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z]+|[!?]")
VadEntry = tuple[float, float, float]


def load_nrc_vad(path: Path | None = None, version: str = DEFAULT_NRC_VERSION) -> dict[str, VadEntry]:
    """Load NRC VAD (`v2.1`, `v2.1_unigrams`, or `v1`) normalized to `[0, 1]`."""
    if path is None:
        if version not in NRC_VAD_FILES:
            raise ValueError(f"Unknown NRC VAD version {version!r}; expected {sorted(NRC_VAD_FILES)}")
        lex_path = NRC_VAD_FILES[version]
    else:
        lex_path = Path(path)
    vad: dict[str, VadEntry] = {}
    with lex_path.open(encoding="utf-8") as fh:
        first = fh.readline().rstrip("\r\n").split("\t")
        is_v2 = len(first) == 4 and first[0].lower() == "term"
        lines = fh if is_v2 else ["\t".join(first), *fh]
        for line in lines:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 4:
                continue
            v, a, d = float(parts[1]), float(parts[2]), float(parts[3])
            if is_v2:
                v, a, d = (v + 1.0) / 2.0, (a + 1.0) / 2.0, (d + 1.0) / 2.0
            vad[parts[0].strip().lower()] = (v, a, d)
    return vad


def _split_lexicon(vad: dict[str, VadEntry]) -> tuple[dict[str, VadEntry], dict[tuple[str, ...], VadEntry], int]:
    """Split a VAD dict into unigrams and tuple-keyed multi-word expressions."""
    uni, mwe = {}, {}
    for term, vals in vad.items():
        if " " in term:
            toks = tuple(WORD_RE.findall(term))
            if len(toks) >= 2:
                mwe[toks] = vals
        else:
            uni[term] = vals
    return uni, mwe, max((len(k) for k in mwe), default=1)


def _align_tokens(
    toks: list[str], uni: dict[str, VadEntry], mwe: dict[tuple[str, ...], VadEntry],
    max_n: int, mwe_first: frozenset[str] | None = None,
) -> list[VadEntry | None]:
    """Greedy longest-match MWE alignment assigning each expression's VAD to its tokens."""
    if max_n <= 1:
        return [uni.get(t) for t in toks]
    n, aligned, i = len(toks), [None] * len(toks), 0
    while i < n:
        if mwe_first is None or toks[i] in mwe_first:
            for length in range(min(max_n, n - i), 1, -1):
                val = mwe.get(tuple(toks[i : i + length]))
                if val is not None:
                    aligned[i : i + length] = [val] * length
                    i += length
                    break
            else:
                aligned[i], i = uni.get(toks[i]), i + 1
            continue
        aligned[i], i = uni.get(toks[i]), i + 1
    return aligned


def _punct_context(seq: list[str], aligned: list[VadEntry | None]) -> tuple[float, float]:
    """Mean arousal within 5 words before `!` and mean valence within 5 words after `?`."""
    entries: list[VadEntry | None | str] = []
    idx = 0
    for tok in seq:
        if tok in ("!", "?"):
            entries.append(tok)
        else:
            entries.append(aligned[idx] if idx < len(aligned) else None)
            idx += 1
    excl_a, quest_v, n_seq = [], [], len(entries)
    for i, item in enumerate(entries):
        if item == "!":
            cnt, j = 0, i - 1
            while j >= 0 and cnt < 5:
                if entries[j] not in ("!", "?"):
                    cnt += 1
                    if entries[j] is not None:
                        excl_a.append(entries[j][1])
                j -= 1
        elif item == "?":
            cnt, j = 0, i + 1
            while j < n_seq and cnt < 5:
                if entries[j] not in ("!", "?"):
                    cnt += 1
                    if entries[j] is not None:
                        quest_v.append(entries[j][0])
                j += 1
    return float(np.mean(excl_a)) if excl_a else 0.5, float(np.mean(quest_v)) if quest_v else 0.5


def _extract_one(text: str, uni: dict[str, VadEntry], mwe: dict[tuple[str, ...], VadEntry], max_n: int) -> dict[str, float]:
    """Compute all 60 `nrc_*` and `ctx_*` features for a single English text."""
    s = "" if pd.isna(text) else str(text)
    toks = WORD_RE.findall(s.lower())
    n_tok = len(toks)
    aligned = _align_tokens(toks, uni, mwe, max_n)
    hits = [e for e in aligned if e is not None]
    nh = len(hits)
    row: dict[str, float] = {"nrc_hit_count_log": float(np.log1p(nh)), "nrc_word_coverage": nh / max(n_tok, 1)}
    if nh > 0:
        arr = np.asarray(hits, dtype=float)
        v, a, d = arr[:, 0], arr[:, 1], arr[:, 2]
        for ax, vec in (("V", v), ("A", a), ("D", d)):
            p = f"nrc_{ax}"
            row[f"{p}_mean"], row[f"{p}_std"] = float(np.mean(vec)), float(np.std(vec, ddof=0))
            row[f"{p}_min"], row[f"{p}_max"] = float(np.min(vec)), float(np.max(vec))
            row[f"{p}_median"] = float(np.median(vec))
            row[f"{p}_q10"], row[f"{p}_q90"] = float(np.quantile(vec, 0.10)), float(np.quantile(vec, 0.90))
            row[f"{p}_fraction_below_040"] = float(np.mean(vec < 0.40))
            row[f"{p}_fraction_above_060"] = float(np.mean(vec > 0.60))
            row[f"{p}_mean_abs_neutral"] = float(np.mean(np.abs(vec - 0.5)))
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
    for e in aligned:
        if e is not None and abs(e[0] - 0.5) > 0.10:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    row["ctx_emotional_run_mean"] = float(np.mean(runs)) if runs else 0.0
    row["ctx_emotional_run_max"] = float(max(runs)) if runs else 0.0

    k = max(n_tok // 3, 1)
    first_s, last_s = aligned[:k], (aligned[-k:] if n_tok > 0 else [])
    d_first = sum(1 for e in first_s if e is not None and abs(e[0] - 0.5) > 0.10) / max(len(first_s), 1)
    d_last = sum(1 for e in last_s if e is not None and abs(e[0] - 0.5) > 0.10) / max(len(last_s), 1)
    row["ctx_emotional_word_density_first_third"] = float(d_first)
    row["ctx_emotional_word_density_last_third"] = float(d_last)
    row["ctx_emotional_first_last_gap"] = float(d_last - d_first)

    neg_mask, int_mask = np.zeros(n_tok, dtype=bool), np.zeros(n_tok, dtype=bool)
    for i, t in enumerate(toks):
        if t in NEGATIONS:
            neg_mask[i + 1 : min(i + 5, n_tok)] = True
        if t in INTENSIFIERS:
            int_mask[i + 1 : min(i + 4, n_tok)] = True
    neg_v = [e[0] for i, e in enumerate(aligned) if e is not None and neg_mask[i]]
    neg_a = [e[1] for i, e in enumerate(aligned) if e is not None and neg_mask[i]]
    int_m = [abs(e[0] - 0.5) for i, e in enumerate(aligned) if e is not None and int_mask[i]]
    denom = max(nh, 1)
    row["ctx_negation_scope_hit_fraction"] = len(neg_v) / denom
    row["ctx_negation_scope_positive_fraction"] = sum(1 for x in neg_v if x > 0.6) / denom
    row["ctx_negation_scope_negative_fraction"] = sum(1 for x in neg_v if x < 0.4) / denom
    row["ctx_negation_scope_valence_mean"] = float(np.mean(neg_v)) if neg_v else 0.5
    row["ctx_negation_scope_arousal_mean"] = float(np.mean(neg_a)) if neg_a else 0.5
    row["ctx_intensifier_scope_hit_fraction"] = len(int_m) / denom
    row["ctx_intensifier_scope_magnitude_mean"] = float(np.mean(int_m)) if int_m else 0.0
    row["ctx_before_exclamation_arousal_mean"], row["ctx_after_question_valence_mean"] = _punct_context(
        WORD_OR_PUNCT_RE.findall(s.lower()), aligned,
    )
    adj, mixed = 0, 0
    for i in range(n_tok - 1):
        e1, e2 = aligned[i], aligned[i + 1]
        if e1 is not None and e2 is not None:
            adj += 1
            if (e1[0] < 0.4 and e2[0] > 0.6) or (e1[0] > 0.6 and e2[0] < 0.4):
                mixed += 1
    row["ctx_mixed_valence_local_fraction"] = mixed / adj if adj > 0 else 0.0
    return row


def extract_nrc_ctx(
    texts: pd.Series | list[str],
    vad: dict[str, VadEntry] | None = None,
    version: str = DEFAULT_NRC_VERSION,
) -> pd.DataFrame:
    """Compute all 60 `nrc_*` and `ctx_*` columns for an iterable of English texts."""
    lex = load_nrc_vad(version=version) if vad is None else vad
    uni, mwe, max_n = _split_lexicon(lex)
    index = texts.index if isinstance(texts, pd.Series) else None
    return pd.DataFrame([_extract_one(t, uni, mwe, max_n) for t in texts], index=index, columns=NRC_COLS + CTX_COLS)
