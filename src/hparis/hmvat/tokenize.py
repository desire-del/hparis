# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Tokenisation with tiktoken (cl100k_base, `encode_ordinary`), compact vocabulary, cache.

- Only the fixed byte-pair *segmentation* of tiktoken is used. No embedding or weight comes
  with it: every token embedding of HMVAT is randomly initialised and learned on our corpus.
  Rules status: grey zone, to confirm with the organisers (docs/HMVAT.md section 9). The
  `words` backend (corpus-built word vocabulary, no external artefact) is the fallback.
- Compact vocabulary: tokens seen >= min_count times in the TRAIN texts get an id; the rest map
  to UNK. Reserved ids: PAD 0, UNK 1, CLS 2, MASK 3. The mapping is saved (vocab.json).
- Cache: one flat int32 array of compact ids + int64 offsets per split (no truncation).
- Chunks: each speech is cut into consecutive chunks of `chunk_len` tokens (the last one is
  shorter); nothing is dropped, long speeches simply have more chunks.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

PAD, UNK, CLS, MASK = 0, 1, 2, 3
N_SPECIAL = 4
# Negation / polarity-flipping words (FR + EN): never masked by the consistency augmentation.
NEGATIONS = ["not", "no", "never", "nor", "neither", "nobody", "nothing", "none", "without",
             "cannot", "n't", "ne", "pas", "jamais", "aucun", "aucune", "rien", "personne",
             "sans", "ni", "non", "guère", "nullement"]
_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Tokenizer:
    """Raw-id encoder: tiktoken cl100k_base (default) or a corpus word backend."""

    def __init__(self, backend: str = "tiktoken", encoding: str = "cl100k_base",
                 word_index: dict[str, int] | None = None):
        self.backend = backend
        if backend == "tiktoken":
            os.environ.setdefault("TIKTOKEN_CACHE_DIR",
                                  str(Path(__file__).resolve().parents[3] / "data" / "external"
                                      / "tiktoken"))
            import tiktoken

            self.enc = tiktoken.get_encoding(encoding)
        elif backend == "words":
            self.word_index = word_index if word_index is not None else {}
        else:
            raise ValueError(backend)

    def encode_batch(self, texts: list[str], threads: int = 8) -> list[list[int]]:
        if self.backend == "tiktoken":
            return self.enc.encode_ordinary_batch(texts, num_threads=threads)
        out = []
        for t in texts:
            ids = []
            for w in _WORD_RE.findall(t.lower()):
                if w not in self.word_index:
                    self.word_index[w] = len(self.word_index)
                ids.append(self.word_index[w])
            out.append(ids)
        return out

    def raw_ids_of_words(self, words: list[str]) -> set[int]:
        """Raw ids of single-token spellings of `words` (with / without leading space)."""
        ids: set[int] = set()
        for w in words:
            for form in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                if self.backend == "tiktoken":
                    t = self.enc.encode_ordinary(form)
                    if len(t) == 1:
                        ids.add(t[0])
                elif form.strip().lower() in self.word_index:
                    ids.add(self.word_index[form.strip().lower()])
        return ids


def encode_flat(tok: Tokenizer, texts, batch: int = 50000) -> tuple[np.ndarray, np.ndarray]:
    """Raw ids of all texts as (flat int64 ids, offsets of length n + 1)."""
    lens, chunks = [], []
    texts = ["" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
             for t in texts]
    for s in range(0, len(texts), batch):
        enc = tok.encode_batch(texts[s:s + batch])
        lens.extend(len(e) for e in enc)
        chunks.append(np.fromiter((i for e in enc for i in e), dtype=np.int64))
    offsets = np.zeros(len(texts) + 1, np.int64)
    offsets[1:] = np.cumsum(lens)
    return np.concatenate(chunks) if chunks else np.zeros(0, np.int64), offsets


def build_vocab(raw_ids: np.ndarray, min_count: int) -> dict[int, int]:
    """raw id -> compact id (>= N_SPECIAL), most frequent first, deterministic ties."""
    cnt = Counter(raw_ids.tolist())
    keep = sorted((r for r, c in cnt.items() if c >= min_count), key=lambda r: (-cnt[r], r))
    return {int(r): k + N_SPECIAL for k, r in enumerate(keep)}


def to_compact(raw_ids: np.ndarray, vocab: dict[int, int]) -> np.ndarray:
    if len(raw_ids) == 0:
        return raw_ids.astype(np.int32)
    lut_size = int(max(raw_ids.max(), max(vocab) if vocab else 0)) + 1
    lut = np.full(lut_size, UNK, np.int32)
    lut[np.fromiter(vocab.keys(), np.int64)] = np.fromiter(vocab.values(), np.int32)
    return lut[raw_ids]


def save_vocab(path: Path, vocab: dict[int, int], meta: dict) -> None:
    path.write_text(json.dumps({"meta": meta, "raw_to_compact": {str(k): v for k, v in
                                                                  vocab.items()}}))


def load_vocab(path: Path) -> tuple[dict[int, int], dict]:
    d = json.loads(path.read_text())
    return {int(k): v for k, v in d["raw_to_compact"].items()}, d["meta"]


def chunk_spans(n_tokens: int, chunk_len: int) -> list[tuple[int, int]]:
    """Consecutive [start, end) spans covering all tokens (one empty span for empty text)."""
    if n_tokens == 0:
        return [(0, 0)]
    return [(s, min(s + chunk_len, n_tokens)) for s in range(0, n_tokens, chunk_len)]


def n_chunks(lengths: np.ndarray, chunk_len: int) -> np.ndarray:
    return np.maximum(1, -(-lengths // chunk_len))
