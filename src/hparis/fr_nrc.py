# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""French NRC VAD scorer read on the ORIGINAL French text (`docs/V6_EXPERIMENTS.md`, `docs/METHOD_V6.md`).

The provided `nrc_*` columns were computed by the organisers on an English translation we do
not have. This component reads the French text itself with the French version of NRC VAD v1
(Mohammad 2018; English entries machine-translated by the author, Google Translate 2022),
file `data/external/nrc_vad/French-NRC-VAD-Lexicon.txt`, scores in [0, 1].

Choices, measured on the French speeches of the 10k sample (Spearman with the provided
translation-based NRC means; English NRC on English text reaches 0.83 / 0.78 as a ceiling):
- elided prefixes (l', d', qu', jusqu'...) are dropped, accents kept;
- multi-word entries are matched greedily, longest first, then single words;
- valence: exact match with a Snowball-stem fallback, after removing function words and
  frequent machine-translation false friends (e.g. "est" from "east"): rho 0.52;
- arousal: stemmed matching (procedural words such as "avis" no longer flip short speeches):
  rho 0.40 instead of 0.17;
- a speech needs at least `min_hits` matched words, otherwise the score is NaN and the
  ensemble falls back on `FrenchBridge` (short procedural speeches are unreliable).
Stemming uses nltk's rule-based Snowball stemmer (no model, no download). Built by
`ensemble_build.py` and blended at 25 % weight on French speeches in `ensemble_text.combine_scores`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hparis import config

FR_NRC_FILE = config.ROOT / "data" / "external" / "nrc_vad" / "French-NRC-VAD-Lexicon.txt"
TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
ELISIONS = frozenset({"l", "d", "j", "n", "s", "c", "m", "t", "qu", "jusqu", "lorsqu",
                      "puisqu", "quoiqu"})
# Function words, forms of address and machine-translation false friends removed from the
# valence lookup (reviewed list; e.g. "est" comes from the English "east", "un" from "a").
STOPWORDS = frozenset(["le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "à", "a", "est", "sont", "être", "été", "ai", "as", "avons", "avez", "ont", "suis", "es", "sommes", "êtes", "et", "ou", "mais", "donc", "or", "ni", "car", "que", "qui", "quoi", "dont", "où", "ce", "cet", "cette", "ces", "se", "sa", "son", "ses", "leur", "leurs", "mon", "ma", "mes", "ton", "ta", "tes", "notre", "nos", "votre", "vos", "il", "elle", "ils", "elles", "on", "nous", "vous", "je", "tu", "me", "te", "lui", "y", "en", "ne", "pas", "plus", "par", "pour", "sur", "sous", "dans", "avec", "sans", "chez", "vers", "entre", "comme", "si", "tout", "tous", "toute", "toutes", "très", "bien", "aussi", "même", "fait", "faire", "peut", "doit", "cela", "ça", "ceci", "monsieur", "madame", "messieurs", "mesdames"])


def tokenize(text: str) -> list[str]:
    """Lowercase French tokens with accents kept and elided prefixes dropped."""
    return [t for t in TOKEN.findall(str(text).lower()) if t not in ELISIONS]


def _stemmer():
    """nltk Snowball French stemmer (rule-based, bundled with nltk)."""
    from nltk.stem.snowball import FrenchStemmer

    return FrenchStemmer().stem


def build_lookup(entries: pd.DataFrame, stem=None, drop: frozenset = frozenset()):
    """Build `(single, multi, max_ngram)` lookup dicts mapping tokens/stems to mean `(V, A)`."""
    acc: dict = {}
    for phrase, v, a in entries[["french", "valence", "arousal"]].itertuples(index=False):
        toks = tokenize(phrase)
        if not toks or (len(toks) == 1 and toks[0] in drop):
            continue
        key = tuple(stem(t) for t in toks) if stem else tuple(toks)
        acc.setdefault(key, []).append((v, a))
    single = {k[0]: np.mean(v, axis=0) for k, v in acc.items() if len(k) == 1}
    multi = {k: np.mean(v, axis=0) for k, v in acc.items() if len(k) > 1}
    return single, multi, max([len(k) for k in multi] + [1])


def match_scores(
    tokens: list[str],
    lookup,
    fallback=None,
    first_words: frozenset[str] | None = None,
) -> list[np.ndarray]:
    """Greedy longest match; `fallback=(single_stem_dict, stem)` for unmatched words."""
    single, multi, max_n = lookup
    n_tok = len(tokens)
    hits, i = [], 0
    while i < n_tok:
        tok = tokens[i]
        if max_n > 1 and (first_words is None or tok in first_words):
            for n in range(min(max_n, n_tok - i), 1, -1):
                key = tuple(tokens[i:i + n])
                if key in multi:
                    hits.append(multi[key])
                    i += n
                    break
            else:
                if tok in single:
                    hits.append(single[tok])
                elif fallback is not None:
                    st = fallback[1](tok)
                    if st in fallback[0]:
                        hits.append(fallback[0][st])
                i += 1
        else:
            if tok in single:
                hits.append(single[tok])
            elif fallback is not None:
                st = fallback[1](tok)
                if st in fallback[0]:
                    hits.append(fallback[0][st])
            i += 1
    return hits


def load_entries(path=FR_NRC_FILE) -> pd.DataFrame:
    """French NRC VAD entries: columns french, valence, arousal."""
    raw = pd.read_csv(path, sep="\t", keep_default_na=False, quoting=3)
    out = raw.rename(columns={"French Word": "french", "Valence": "valence", "Arousal": "arousal"})
    out = out[out["french"].astype(str).str.strip() != ""]
    return out[["french", "valence", "arousal"]].astype({"valence": float, "arousal": float})


@dataclass
class FrenchNRCScorer:
    """Valence (exact + stem fallback, no stopwords) and arousal (stemmed) on French text."""

    entries: pd.DataFrame = field(default_factory=load_entries, repr=False)
    min_hits: int = 3

    def __post_init__(self) -> None:
        stem = _stemmer()
        self._stem = stem
        self._val_exact = build_lookup(self.entries, drop=STOPWORDS)
        self._val_stem = build_lookup(self.entries, stem=stem, drop=STOPWORDS)[0]
        self._aro = build_lookup(self.entries, stem=stem)

    def score(self, texts: pd.Series) -> pd.DataFrame:
        """Per-speech mean valence / arousal (NaN below `min_hits` matches) and hit counts."""
        stem_cache = getattr(self, "_stem_cache", None)
        if stem_cache is None:
            stem_cache = {}
            self._stem_cache = stem_cache
        raw_stem = self._stem

        def stem_cached(tok: str) -> str:
            res = stem_cache.get(tok)
            if res is None:
                res = raw_stem(tok)
                stem_cache[tok] = res
            return res

        val_first = getattr(self, "_val_first", None)
        if val_first is None:
            val_first = frozenset(k[0] for k in self._val_exact[1])
            self._val_first = val_first
        aro_first = getattr(self, "_aro_first", None)
        if aro_first is None:
            aro_first = frozenset(k[0] for k in self._aro[1])
            self._aro_first = aro_first

        val_fb = (self._val_stem, stem_cached)
        min_hits = self.min_hits
        rows = []
        for text in texts.fillna("").astype(str):
            toks = tokenize(text)
            v_hits = match_scores(toks, self._val_exact, val_fb, val_first)
            a_hits = match_scores([stem_cached(t) for t in toks], self._aro, None, aro_first)
            nv, na = len(v_hits), len(a_hits)
            # Below min_hits, return NaN so combine_scores keeps pure FrenchBridge (100% vs 75/25).
            rows.append((
                sum(float(h[0]) for h in v_hits) / nv if nv >= min_hits else np.nan,
                sum(float(h[1]) for h in a_hits) / na if na >= min_hits else np.nan,
                nv, na,
            ))
        return pd.DataFrame(rows, index=texts.index,
                            columns=["valence", "arousal", "hits_valence", "hits_arousal"])
