# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT architecture (PyTorch, every parameter randomly initialised, nothing pretrained).

A. FeatureTransformer: one token per numeric variable, e_j = x_j W_j + b_j + g_group(j);
   missing -> learned per-feature [MISS]_j, masked -> shared [MASK]; GloVe block -> k tokens
   (its 50 dimensions are not individually meaningful); + [CLS_F] and a parliament token.
B. TextTransformer: tiktoken chunks of <= 128 tokens, [CLS] + learned positions + padding mask
   -> one vector per chunk -> a small Transformer over the chunks of the speech (discourse
   level); tied MLM head.
C. CrossViewTransformer: [VAL], [ARO], [CTX] + per-group summaries of the feature tokens +
   chunk vectors, 2 layers. Chunk-level scores v_c = head(LN(VAL + P h_c)) are pooled into the
   speech score (mean / token-count weighted / attention); without text, s = head(LN(VAL)).
Decoders: valence targets from [VAL, CTX], arousal targets from [ARO, CTX], dominance from
all three, and a one-factor decoder that ties each family score to the scalar score:
   family_k ~ softplus(a_k) * s_axis + r_k(nuisance)   (nuisance = parliament, length, coverage)
so s_V / s_A must carry the factor shared by the valence / arousal indicator families.
Identifiability: a nuisance covariate in r_k frees s from following the families along that
covariate (e.g. "length" would let any length trend of s go unpunished, since in-batch pairs
compare similar lengths). Default: NRC coverage only (measurement reliability), so the levels
across parliaments and lengths follow the teachers' consensus instead of drifting freely.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def encoder(cfg, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(cfg.d, cfg.heads, cfg.ff, cfg.dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(cfg.d),
                                 enable_nested_tensor=False)


def mlp(n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, hidden), nn.GELU(),
                         nn.Linear(hidden, n_out))


class FeatureTransformer(nn.Module):
    def __init__(self, cfg, n_scalar: int, group_ids: list[int], n_groups: int, n_glove: int,
                 n_sources: int):
        super().__init__()
        d = cfg.d
        self.n_scalar, self.n_glove, self.k_glove = n_scalar, n_glove, max(cfg.glove_tokens, 0)
        self.W = nn.Parameter(torch.randn(n_scalar, d) * 0.02)
        self.b = nn.Parameter(torch.randn(n_scalar, d) * 0.02)
        self.miss = nn.Parameter(torch.randn(n_scalar, d) * 0.02)
        self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.register_buffer("gid", torch.tensor(group_ids, dtype=torch.long))
        self.group_emb = nn.Embedding(n_groups + 1, d)        # last id = glove group
        self.src_emb = nn.Embedding(n_sources, d)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        if n_glove:
            k = self.k_glove or n_glove
            self.glove_in = nn.Linear(n_glove, k * d) if self.k_glove else None
            self.glove_W = None if self.k_glove else nn.Parameter(torch.randn(n_glove, d) * .02)
            self.glove_pos = nn.Parameter(torch.randn(k, d) * 0.02)
            self.glove_out = nn.Linear(k * d, n_glove)
        self.enc = encoder(cfg, cfg.feat_layers)
        self.U = nn.Parameter(torch.randn(n_scalar, d) * 0.02)  # per-feature MFM decoders
        self.c = nn.Parameter(torch.zeros(n_scalar))

    @property
    def n_glove_tokens(self) -> int:
        return (self.k_glove or self.n_glove) if self.n_glove else 0

    def tokens(self, x, src, mfm_mask=None, glove_masked=None):
        """x: (B, n_scalar + n_glove) with NaN. Returns (B, 2 + n_scalar + k, d)."""
        B = x.shape[0]
        xs, xg = x[:, :self.n_scalar], torch.nan_to_num(x[:, self.n_scalar:])
        obs = torch.isfinite(xs)
        e = torch.nan_to_num(xs).unsqueeze(-1) * self.W
        e = torch.where(obs.unsqueeze(-1), e, self.miss.expand(B, -1, -1))
        if mfm_mask is not None:
            e = torch.where(mfm_mask.unsqueeze(-1), self.mask_emb.expand_as(e), e)
        e = e + self.b + self.group_emb(self.gid)
        parts = [self.cls.expand(B, 1, -1), self.src_emb(src).unsqueeze(1), e]
        if self.n_glove:
            k = self.n_glove_tokens
            g = (self.glove_in(xg).view(B, k, -1) if self.k_glove
                 else xg.unsqueeze(-1) * self.glove_W)
            if glove_masked is not None:
                g = torch.where(glove_masked.view(B, 1, 1), self.mask_emb.expand_as(g), g)
            parts.append(g + self.glove_pos + self.group_emb.weight[-1])
        return torch.cat(parts, 1)

    def forward(self, x, src, mfm_mask=None, glove_masked=None, keep=None, pad=None):
        """keep: token positions to use (static subset, e.g. the blind view); pad: (B, T')
        True = token removed from attention (feature / view dropout)."""
        t = self.tokens(x, src, mfm_mask, glove_masked)
        if keep is not None:
            t = t[:, keep]
        return self.enc(t, src_key_padding_mask=pad)

    def reconstruct(self, h):
        """Full-view outputs -> (scalar predictions (B, n_scalar), glove (B, n_glove))."""
        hs = h[:, 2:2 + self.n_scalar]
        xs = (hs * self.U).sum(-1) + self.c
        xg = None
        if self.n_glove:
            xg = self.glove_out(h[:, 2 + self.n_scalar:].reshape(h.shape[0], -1))
        return xs, xg


class TextTransformer(nn.Module):
    def __init__(self, cfg, vocab_size: int, chunk_len: int, max_chunks: int = 64):
        super().__init__()
        d = cfg.d
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.pos_emb = nn.Embedding(chunk_len + 1, d)
        self.enc = encoder(cfg, cfg.text_layers)
        self.chunk_pos = nn.Embedding(max_chunks, d)
        self.chunk_enc = encoder(cfg, cfg.chunk_layers) if cfg.chunk_layers else None
        self.mlm_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.mlm_bias = nn.Parameter(torch.zeros(vocab_size))
        self.max_chunks = max_chunks

    def encode_chunks(self, tok):
        """tok: (C, L) with CLS at 0 and PAD = 0 -> token outputs (C, L, d)."""
        pos = torch.arange(tok.shape[1], device=tok.device)
        h = self.tok_emb(tok) + self.pos_emb(pos)
        return self.enc(h, src_key_padding_mask=tok.eq(0))

    def mlm_logits(self, h_masked):
        return self.mlm_head(h_masked) @ self.tok_emb.weight.T + self.mlm_bias

    def discourse(self, chunk_vec, chunk_map):
        """Chunk vectors (C, d) -> (B, Cmax, d) contextualised within each speech, pad mask."""
        pad = chunk_map.lt(0)
        h = chunk_vec[chunk_map.clamp(min=0)]
        pos = torch.arange(chunk_map.shape[1], device=h.device).clamp(max=self.max_chunks - 1)
        h = h + self.chunk_pos(pos)
        if self.chunk_enc is not None:
            h = self.chunk_enc(h, src_key_padding_mask=pad)
        return h.masked_fill(pad.unsqueeze(-1), 0.0), pad


class HMVAT(nn.Module):
    def __init__(self, cfg, meta: dict, vocab_size: int = 0):
        super().__init__()
        m = cfg.model
        d = m.d
        self.cfg = cfg
        cols, groups = meta["cols"], meta["groups"]
        self.group_names = [g for g in meta["group_names"] if g != "glove"]
        gix = {g: k for k, g in enumerate(self.group_names)}
        self.scalar_cols = [c for c, g in zip(cols, groups, strict=True) if g != "glove"]
        self.glove_cols = [c for c, g in zip(cols, groups, strict=True) if g == "glove"]
        # model column order: scalar columns, then glove
        self.col_order = self.scalar_cols + self.glove_cols
        sgroups = [gix[g] for c, g in zip(cols, groups, strict=True) if g != "glove"]
        self.feat = FeatureTransformer(m, len(self.scalar_cols), sgroups, len(self.group_names),
                                       len(self.glove_cols), len(meta["sources"]))
        n_tok = 2 + len(self.scalar_cols) + self.feat.n_glove_tokens
        blind = set(meta["blind"])
        pos = {c: 2 + k for k, c in enumerate(self.scalar_cols)}
        keep = [0, 1] + [pos[c] for c in self.scalar_cols if c in blind]
        keep += list(range(2 + len(self.scalar_cols), n_tok))
        self.register_buffer("blind_keep", torch.tensor(keep, dtype=torch.long))
        # group id of each kept token (-1 = CLS / source, n_groups = glove) for summaries
        kg = [-1, -1] + [sgroups[p - 2] for p in keep[2:] if p < 2 + len(self.scalar_cols)]
        kg += [len(self.group_names)] * self.feat.n_glove_tokens
        self.register_buffer("blind_group", torch.tensor(kg, dtype=torch.long))
        self.n_summary = len(self.group_names) + 2           # groups + glove + CLS_F
        self.text = (TextTransformer(m, vocab_size, cfg.text.chunk_len)
                     if cfg.text.enabled else None)
        self.special = nn.Parameter(torch.randn(3, d) * 0.02)   # [VAL], [ARO], [CTX]
        self.type_emb = nn.Embedding(3, d)                       # special / feature / chunk
        self.summary_emb = nn.Embedding(self.n_summary, d)
        self.xview = encoder(m, m.xview_layers)
        self.chunk_proj = nn.Linear(d, d)
        self.head_v = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head_a = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.att = nn.Linear(d, 2)                               # attention pooling, per axis
        tidx = {c: k for k, c in enumerate(self.col_order)}
        self.target_idx = {k: [tidx[c] for c in v] for k, v in meta["targets"].items()}
        nt = {k: len(v) for k, v in self.target_idx.items()}
        self.dec_v = mlp(2 * d, nt["valence"], d)
        self.dec_a = mlp(2 * d, nt["arousal"], d)
        self.dec_d = mlp(3 * d, nt["dominance"], d)
        n_fam = len(meta["family_names"])
        self.load_raw = nn.Parameter(torch.zeros(n_fam))      # softplus(0) ~ 0.69 > 0
        # nuisance covariates of the factor decoder (columns of b["nuis"]: log_n_words,
        # nrc_hit_count_log, nrc_word_coverage); "source" adds a parliament one-hot
        self.n_sources = len(meta["sources"])
        cols = {"length": [0], "coverage": [1, 2], "source": []}
        self.nuis_cols = sorted({c for k in m.nuisance for c in cols[k]})
        self.nuis_source = "source" in m.nuisance
        self.nuis = nn.Linear(self.n_sources * self.nuis_source + len(self.nuis_cols), n_fam)

    # ---- pieces -------------------------------------------------------------------------
    def summaries(self, h, pad):
        """Masked mean of the visible blind feature tokens per group (+ glove) and CLS_F."""
        B = h.shape[0]
        vis = ~pad if pad is not None else torch.ones(h.shape[:2], dtype=torch.bool,
                                                       device=h.device)
        G = self.n_summary - 1
        onehot = F.one_hot(self.blind_group.clamp(min=0), G).to(h.dtype)
        onehot = onehot * self.blind_group.ge(0).unsqueeze(-1).to(h.dtype)
        w = onehot.unsqueeze(0) * vis.unsqueeze(-1).to(h.dtype)          # (B, T, G)
        cnt = w.sum(1)                                                     # (B, G)
        s = torch.einsum("btg,btd->bgd", w, h) / cnt.clamp(min=1).unsqueeze(-1)
        s = torch.cat([h[:, :1], s], 1)                                    # CLS_F first
        miss = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=h.device),
                          cnt.eq(0)], 1)
        return s + self.summary_emb.weight, miss

    def forward_affect(self, b, feat_pad=None, drop_text=None, tok=None):
        """Blind affect pass -> dict(s (B,2), val/aro/ctx (B,d), chunk scores, text outputs)."""
        x, src = b["x"], b["src"]
        hf = self.feat(x, src, keep=self.blind_keep, pad=feat_pad)
        summ, smiss = self.summaries(hf, feat_pad)
        B = x.shape[0]
        parts = [self.special.expand(B, -1, -1) + self.type_emb.weight[0],
                 summ + self.type_emb.weight[1]]
        masks = [torch.zeros(B, 3, dtype=torch.bool, device=x.device), smiss]
        out = {}
        if self.text is not None and "tok" in b:
            tok = b["tok"] if tok is None else tok
            ht = self.text.encode_chunks(tok)
            out["text_h"] = ht
            hc, cpad = self.text.discourse(ht[:, 0], b["chunk_map"])
            if drop_text is not None:
                cpad = cpad | drop_text.unsqueeze(1)
            parts.append(hc + self.type_emb.weight[2])
            masks.append(cpad)
        h = self.xview(torch.cat(parts, 1), src_key_padding_mask=torch.cat(masks, 1))
        val, aro, ctx = h[:, 0], h[:, 1], h[:, 2]
        out.update(val=val, aro=aro, ctx=ctx)
        glob = torch.cat([self.head_v(val), self.head_a(aro)], 1)        # (B, 2)
        if self.text is not None and "tok" in b:
            hc = h[:, 3 + summ.shape[1]:]
            z = self.chunk_proj(hc)
            cs = torch.cat([self.head_v(val.unsqueeze(1) + z),
                            self.head_a(aro.unsqueeze(1) + z)], -1)       # (B, C, 2)
            w = self.pool_weights(hc, b, cpad)                            # (B, C, 2)
            has = (~cpad).any(1, keepdim=True)
            s = torch.where(has, (w * cs).sum(1), glob)
            out.update(chunk_scores=cs, chunk_weights=w, chunk_pad=cpad)
        else:
            s = glob
        out["s"] = s
        return out

    def pool_weights(self, hc, b, cpad):
        mode = self.cfg.model.pooling
        if mode == "mean":
            w = (~cpad).float().unsqueeze(-1).expand(-1, -1, 2)
        elif mode == "weighted":
            n = b["chunk_ntok"][b["chunk_map"].clamp(min=0)].clamp(min=1.0)
            w = (n * (~cpad).float()).unsqueeze(-1).expand(-1, -1, 2)
        elif mode == "attention":
            a = self.att(hc).masked_fill(cpad.unsqueeze(-1), float("-inf"))
            return torch.nan_to_num(torch.softmax(a, 1))
        else:
            raise ValueError(mode)
        return w / w.sum(1, keepdim=True).clamp(min=1e-6)

    def decode(self, out, b):
        """Cross-view decoders + one-factor decoder (predictions in robust-z units)."""
        val, aro, ctx = out["val"], out["aro"], out["ctx"]
        parts = [b["nuis"][:, self.nuis_cols]]
        if self.nuis_source:
            parts.append(F.one_hot(b["src"], self.n_sources).to(b["nuis"].dtype))
        nuis = torch.cat(parts, 1)
        s = out["s"]
        n_half = self.load_raw.shape[0] // 2
        sf = torch.cat([s[:, :1].expand(-1, n_half), s[:, 1:].expand(-1, n_half)], 1)
        return {"valence": self.dec_v(torch.cat([val, ctx], 1)),
                "arousal": self.dec_a(torch.cat([aro, ctx], 1)),
                "dominance": self.dec_d(torch.cat([val, aro, ctx], 1)),
                "family": F.softplus(self.load_raw) * sf + self.nuis(nuis)}
