# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT data: one-off cache (`prepare`), split arrays, length-bucketed batch stream.

Cache (data/processed/hmvat/, gitignored), built once by `scripts/hmvat.py prepare`:
  {tr,va,te}_x.npy     robust-z features (float16, NaN = missing or 0.5 fallback), clip +-5
  {tr,va,te}_meta.npz  source code, 6 family scores, reliabilities, duplicate weight,
                       nuisance covariates, ids (test), token counts
  tokens_{tr,va,te}.npz compact token ids (flat) + offsets ; vocab.json ; columns.json
The split is the grouped CPAR split (5 % of train by hash of the normalised text), so all
copies of a text fall on the same side. Robust statistics come from the training part only.
"""
from __future__ import annotations

import json
import time

import numpy as np

from hparis import config as pconfig
from hparis.columns import allowed_numeric_columns
from hparis.cpar import grouped_split
from hparis.data import load
from hparis.hmvat import tokenize as tk
from hparis.hmvat import views
from hparis.hmvat.config import CACHE_DIR, HMVATCfg
from hparis.preprocess import mask_defaults

SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
SPLITS = ("tr", "va", "te")


def _robust_stats(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x, axis=0)
    q1, q3 = np.nanpercentile(x, [25, 75], axis=0)
    sd = np.nanstd(x, axis=0)
    s = np.where(q3 - q1 > 0, (q3 - q1) / 1.349, np.where(sd > 0, sd, 1.0))
    return np.stack([med, s]).astype(np.float32)


def _scale(x: np.ndarray, st: np.ndarray) -> np.ndarray:
    return np.clip((x - st[0]) / st[1], -5, 5).astype(np.float32)


def prepare(cfg: HMVATCfg, log=print) -> None:
    """Build the whole cache (features, targets, tokens). ~5-10 min, ~6 GB RAM peak."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    test = load(pconfig.TEST_PREP)
    allowed = allowed_numeric_columns(test)
    cols = views.token_columns(allowed)
    need = list(dict.fromkeys(["id", "source", "clean_text", "text_norm", "n_copies_norm",
                               "nrc_n_hits", *views.FLAGS, *cols]))
    test = test[need]
    train = load(pconfig.TRAIN_PREP, columns=need)
    split_file = pconfig.DATA_PROCESSED / "cpar" / "split.npz"
    is_val = (np.load(split_file)["is_val"] if split_file.exists()
              else grouped_split(train["text_norm"]))
    assert len(is_val) == len(train)
    frames = {"tr": train[~is_val].reset_index(drop=True),
              "va": train[is_val].reset_index(drop=True), "te": test}
    del train, test
    log(f"[{time.perf_counter() - t0:.0f}s] loaded: " +
        ", ".join(f"{k} {len(v):,}" for k, v in frames.items()) + f"; {len(cols)} token columns")

    stats = fam_stats = None
    for name in SPLITS:
        df = frames[name]
        m = mask_defaults(df)
        x = m[cols].to_numpy(np.float32)
        if stats is None:
            stats = _robust_stats(x)
        z = _scale(x, stats)
        fam, fam_stats = views.family_scores_z(z, cols, df["nrc_no_hit"].to_numpy(), fam_stats)
        hits = df["nrc_n_hits"].to_numpy(float)
        words = np.exp(df["log_n_words"].to_numpy(float))
        rel = np.stack([hits / (hits + 5.0), words / (words + 100.0)], 1).astype(np.float32)
        nuis = z[:, [cols.index(c) for c in ("log_n_words", "nrc_hit_count_log",
                                             "nrc_word_coverage")]]
        np.save(CACHE_DIR / f"{name}_x.npy", z.astype(np.float16))
        np.savez(CACHE_DIR / f"{name}_meta.npz",
                 src=df["source"].map({s: k for k, s in enumerate(SOURCES)}).to_numpy(np.int8),
                 fam=fam, rel=rel, dupw=(1 / np.sqrt(df["n_copies_norm"].to_numpy(float))
                                         ).astype(np.float32),
                 nuis=np.nan_to_num(nuis).astype(np.float32),
                 ids=df["id"].to_numpy() if name == "te" else np.zeros(0))
        log(f"[{time.perf_counter() - t0:.0f}s] {name}: features + targets cached")

    groups = [views.group_of(c) for c in cols]
    meta = {"cols": cols, "groups": groups, "group_names": sorted(set(groups)),
            "blind": views.blind_columns(cols), "teacher": views.teacher_columns(cols),
            "targets": views.decoder_targets(cols), "scaler": stats.tolist(),
            "family_stats": fam_stats.tolist(), "family_names": views.FAMILY_NAMES,
            "sources": SOURCES, "nuisance": ["log_n_words", "nrc_hit_count_log",
                                            "nrc_word_coverage"]}
    (CACHE_DIR / "columns.json").write_text(json.dumps(meta, indent=1))

    tok = tk.Tokenizer(cfg.text.backend, cfg.text.encoding)
    raw = {k: tk.encode_flat(tok, frames[k]["clean_text"].tolist()) for k in SPLITS}
    vocab = tk.build_vocab(raw["tr"][0], cfg.text.min_count)
    neg = sorted(vocab[r] for r in tok.raw_ids_of_words(tk.NEGATIONS) if r in vocab)
    tk.save_vocab(CACHE_DIR / "vocab.json", vocab,
                  {"backend": cfg.text.backend, "encoding": cfg.text.encoding,
                   "min_count": cfg.text.min_count, "size": len(vocab) + tk.N_SPECIAL,
                   "negation_ids": neg, "specials": {"PAD": tk.PAD, "UNK": tk.UNK,
                                                     "CLS": tk.CLS, "MASK": tk.MASK}})
    for k in SPLITS:
        ids, off = raw[k]
        comp = tk.to_compact(ids, vocab)
        np.savez(CACHE_DIR / f"tokens_{k}.npz", ids=comp, offsets=off)
        lens = np.diff(off)
        log(f"[{time.perf_counter() - t0:.0f}s] tokens {k}: mean {lens.mean():.0f}, "
            f"p99 {np.percentile(lens, 99):.0f}, max {lens.max()}, UNK rate "
            f"{(comp == tk.UNK).mean():.4f}")
    log(f"vocab: {len(vocab) + tk.N_SPECIAL:,} ids, {len(neg)} negation ids")


class SplitData:
    """Arrays of one split, loaded from the cache (features memory-mapped)."""

    def __init__(self, split: str, text: bool, sample: int = 0, seed: int = 0):
        self.meta = json.loads((CACHE_DIR / "columns.json").read_text())
        self.x = np.load(CACHE_DIR / f"{split}_x.npy", mmap_mode="r")
        m = np.load(CACHE_DIR / f"{split}_meta.npz", allow_pickle=True)
        self.src, self.fam, self.rel = m["src"], m["fam"], m["rel"]
        self.dupw, self.nuis, self.ids = m["dupw"], m["nuis"], m["ids"]
        self.n = len(self.src)
        self.rows = np.arange(self.n)
        if sample and sample < self.n:
            self.rows = np.sort(np.random.default_rng(seed).choice(self.n, sample, False))
        self.text = text
        if text:
            t = np.load(CACHE_DIR / f"tokens_{split}.npz")
            self.tok, self.off = t["ids"], t["offsets"]
            self.ntok = np.diff(self.off)
        else:
            self.ntok = None
        cols = self.meta["cols"]
        self.log_len = np.asarray(self.x[:, cols.index("log_n_words")], np.float32)

    def __len__(self) -> int:
        return len(self.rows)


def length_key(data: SplitData, rows: np.ndarray, n_buckets: int) -> np.ndarray:
    """Bucket = parliament x length quantile (tokens if text, else words)."""
    ln = (np.log1p(data.ntok[rows]) if data.text else data.log_len[rows]).astype(float)
    edges = np.quantile(ln, np.linspace(0, 1, n_buckets + 1)[1:-1])
    return data.src[rows].astype(int) * n_buckets + np.searchsorted(edges, ln)


def train_batches(data: SplitData, batch: int, n_buckets: int, rng: np.random.Generator,
                  block: int = 200_000):
    """Endless stream of index batches: rows drawn with probability ~ duplicate weight
    (formulas repeated thousands of times do not dominate), grouped by parliament x length
    so that in-batch pairs compare speeches of similar length and padding stays low."""
    rows = data.rows
    p = data.dupw[rows] / data.dupw[rows].sum()
    while True:
        draw = rows[rng.choice(len(rows), size=min(block, 4 * len(rows)), p=p)]
        key = length_key(data, draw, n_buckets)
        order = np.lexsort((rng.random(len(draw)), key))
        draw, key = draw[order], key[order]
        cuts = np.flatnonzero(np.diff(key)) + 1
        batches = []
        for grp in np.split(draw, cuts):
            batches.extend(grp[s:s + batch] for s in range(0, len(grp), batch)
                           if len(grp[s:s + batch]) >= max(8, batch // 4))
        for k in rng.permutation(len(batches)):
            yield batches[k]


def eval_batches(data: SplitData, batch: int, rows: np.ndarray | None = None):
    """Deterministic batches sorted by length (inference); yields index arrays."""
    rows = data.rows if rows is None else rows
    ln = data.ntok[rows] if data.text else data.log_len[rows]
    order = rows[np.argsort(ln, kind="stable")]
    for s in range(0, len(order), batch):
        yield order[s:s + batch]


def collate(data: SplitData, idx: np.ndarray, chunk_len: int) -> dict:
    """Numpy batch: features, targets and (optionally) chunked tokens."""
    out = {"idx": idx, "x": np.asarray(data.x[idx], np.float32), "src": data.src[idx].astype(
        np.int64), "fam": data.fam[idx], "rel": data.rel[idx], "dupw": data.dupw[idx],
           "nuis": data.nuis[idx]}
    if data.text:
        chunks, owner, pos, ntok = [], [], [], []
        for b, i in enumerate(idx):
            ids = data.tok[data.off[i]:data.off[i + 1]]
            for c, (s, e) in enumerate(tk.chunk_spans(len(ids), chunk_len)):
                chunks.append(ids[s:e])
                owner.append(b)
                pos.append(c)
                ntok.append(e - s)
        lmax = max(len(c) for c in chunks) + 1
        tok = np.zeros((len(chunks), lmax), np.int64)
        tok[:, 0] = tk.CLS
        for k, c in enumerate(chunks):
            tok[k, 1:1 + len(c)] = c
        owner, pos = np.array(owner), np.array(pos)
        cmax = int(pos.max()) + 1
        cmap = np.full((len(idx), cmax), -1, np.int64)
        cmap[owner, pos] = np.arange(len(chunks))
        out.update(tok=tok, chunk_owner=owner, chunk_pos=pos,
                   chunk_ntok=np.array(ntok, np.float32), chunk_map=cmap)
    return out
