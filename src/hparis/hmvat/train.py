# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT training: phases, AdamW + warmup/cosine, clipping, AMP, EMA loss balancing,
checkpoints, gradient-norm monitoring per objective, internal validation.

Phases (each with its own warmup + cosine schedule):
  ssl     masked feature modelling (+ MLM when the text branch is on and `mlm` is selected)
  xview   + cross-view decoders (blind pass: teacher columns absent from the inputs)
  affect  + confidence-weighted ranking, variance regularisation, consistency
The self-supervised objectives stay on in later phases (no forgetting).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hparis.hmvat import losses as L
from hparis.hmvat import tokenize as tk
from hparis.hmvat.config import CACHE_DIR, HMVATCfg
from hparis.hmvat.data import SplitData, collate, eval_batches, train_batches
from hparis.hmvat.infer import to_tensors
from hparis.hmvat.model import HMVAT

PHASES = ("ssl", "xview", "affect")
EMA_BALANCED = {"mfm", "mlm", "xview", "rank"}
PHASE_OBJ = {"ssl": {"mfm", "mlm"}, "xview": {"mfm", "mlm", "xview"},
             "affect": {"mfm", "mlm", "xview", "rank", "var", "cons"}}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str, log=print) -> torch.device:
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            log("CUDA requested but unavailable: falling back to CPU")
            return torch.device("cpu")
        log("WARNING: GPU training requested. Art. 7 ter forbids personal GPUs; use it only "
            "if the organisers confirmed this machine is allowed (docs/HMVAT.md section 9).")
    return torch.device(name)


def amp_dtype(mode: str, device: torch.device):
    if mode == "none" or device.type != "cuda":
        return None
    if mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class Trainer:
    def __init__(self, cfg: HMVATCfg, run_dir: Path, log=print):
        self.cfg, self.run_dir, self.log = cfg, Path(run_dir), log
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tc = cfg.train
        seed_everything(tc.seed)
        if tc.threads:
            torch.set_num_threads(tc.threads)
        self.device = pick_device(tc.device, log)
        self.amp = amp_dtype(tc.amp, self.device)
        self.meta = json.loads((CACHE_DIR / "columns.json").read_text())
        vocab_size, neg = 0, []
        if cfg.text.enabled:
            vmeta = json.loads((CACHE_DIR / "vocab.json").read_text())["meta"]
            vocab_size, neg = vmeta["size"], vmeta["negation_ids"]
            self.vocab_meta = vmeta
        self.vocab_size = vocab_size
        self.neg_ids = torch.tensor(neg, dtype=torch.long, device=self.device)
        self.tr = SplitData("tr", cfg.text.enabled, tc.train_sample, tc.seed)
        self.va = SplitData("va", cfg.text.enabled, tc.val_sample, tc.seed)
        self.model = HMVAT(cfg, self.meta, vocab_size).to(self.device)
        if tc.init_from:   # warm start (e.g. a healthy phase checkpoint); optimizer restarts
            ck = torch.load(tc.init_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            log(f"weights initialised from {tc.init_from}")
        cols = self.meta["cols"]
        self.perm = np.array([cols.index(c) for c in self.model.col_order])
        self.n_scalar = len(self.model.scalar_cols)
        self.n_groups = len(self.model.group_names)
        teach = set(self.meta["teacher"])
        self.teacher_pos = torch.tensor([c in teach for c in self.model.scalar_cols],
                                        device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(tc.seed)
        self.ema: dict[str, float] = {}
        self.step = 0
        self.history: list[dict] = []
        n_par = sum(p.numel() for p in self.model.parameters())
        log(f"HMVAT {cfg.variant}: {n_par / 1e6:.2f} M parameters (random init), "
            f"{self.n_scalar} scalar + {len(self.model.glove_cols)} GloVe columns, "
            f"blind view {len(self.model.blind_keep)} tokens, text {cfg.text.enabled}, "
            f"device {self.device}, amp {self.amp}")

    # ---- batches --------------------------------------------------------------------------
    def tensors(self, nb: dict) -> dict:
        return to_tensors(nb, self.perm, self.device)

    def batch_stream(self, data: SplitData, seed: int):
        rng = np.random.default_rng(seed)
        for idx in train_batches(data, self.cfg.train.batch, self.cfg.train.length_buckets, rng):
            yield self.tensors(collate(data, idx, self.cfg.text.chunk_len))

    # ---- objectives -----------------------------------------------------------------------
    def pref_sources(self, b, axis: int):
        f = b["fam"][:, 3 * axis: 3 * axis + 3]
        lc = torch.nanmean(f[:, :2], 1)
        return torch.stack([lc, f[:, 2]], 1), b["rel"]

    def feature_dropout(self, B: int, p: float):
        T = len(self.model.blind_keep)
        pad = torch.rand(B, T, generator=self.gen, device=self.device) < p
        pad[:, :2] = False
        return pad

    def mlm_loss(self, h, tok, sel, cap: int = 1024):
        """Cross-entropy on at most `cap` masked positions (the vocabulary logits are the
        memory peak: positions x 47 688 floats)."""
        pos = sel.nonzero()
        if len(pos) == 0:
            return h.sum() * 0
        if len(pos) > cap:
            pos = pos[torch.randperm(len(pos), generator=self.gen, device=pos.device)[:cap]]
        hp = h[pos[:, 0], pos[:, 1]]
        return F.cross_entropy(self.model.text.mlm_logits(hp), tok[pos[:, 0], pos[:, 1]])

    def losses(self, b: dict, objectives: set, monitor: bool = False) -> tuple[dict, dict]:
        cfg, lc = self.cfg, self.cfg.loss
        model, out, stats = self.model, {}, {}
        x = b["x"]
        B = x.shape[0]
        if "mfm" in objectives:
            xs = x[:, :self.n_scalar]
            m, gm = L.mfm_mask(xs, model.feat.gid, self.n_groups, lc.mfm_ratio,
                               lc.group_mask_prob, self.gen)
            tmask = torch.rand(B, generator=self.gen, device=self.device) < 0.15
            m = m | (tmask.unsqueeze(1) & self.teacher_pos & torch.isfinite(xs))
            h = model.feat(x, b["src"], mfm_mask=m, glove_masked=gm)
            xs_hat, xg_hat = model.feat.reconstruct(h)
            loss = L.huber_masked(xs_hat, xs, m, lc.huber_delta)
            if xg_hat is not None and gm.any():
                xg = x[:, self.n_scalar:]
                loss = loss + 0.5 * L.huber_masked(xg_hat, xg, gm.unsqueeze(1).expand_as(xg),
                                                   lc.huber_delta)
            out["mfm"] = loss
        text = model.text is not None and "tok" in b
        affect = objectives & {"xview", "rank", "var", "cons"}
        mlm_on = "mlm" in objectives and text
        if mlm_on and ("cons" not in objectives or not affect):
            tok_m, sel = L.mask_tokens(b["tok"], cfg.text.mlm_prob, self.vocab_size,
                                       bert=True, gen=self.gen)
            ht = model.text.encode_chunks(tok_m)
            out["mlm"] = self.mlm_loss(ht, b["tok"], sel)
        if not affect:
            return out, stats
        cons = "cons" in objectives
        pad1 = self.feature_dropout(B, lc.feat_dropout) if cons else None
        o1 = model.forward_affect(b, feat_pad=pad1)
        o2 = None
        if cons:
            pad2 = self.feature_dropout(B, lc.feat_dropout)
            glove = torch.arange(len(model.blind_keep), device=self.device) >= \
                len(model.blind_keep) - model.feat.n_glove_tokens
            dropg = torch.rand(B, generator=self.gen, device=self.device) < lc.view_dropout
            pad2 = pad2 | (dropg.unsqueeze(1) & glove.unsqueeze(0))
            drop_t, tok2, sel = None, None, None
            if text:
                drop_t = torch.rand(B, generator=self.gen, device=self.device) < lc.view_dropout
                # feature-view dropout: text only (CLS_F kept so attention is never empty);
                # never together with text dropout. Makes the text-only path in-distribution
                # (needed to test the text branch on EmoBank, which has no provided columns)
                dropf = (torch.rand(B, generator=self.gen, device=self.device)
                         < lc.feat_view_dropout) & ~drop_t
                pad2 = pad2 | (dropf.unsqueeze(1) & (torch.arange(pad2.shape[1],
                                                                  device=self.device) > 0))
                p = cfg.text.mlm_prob if mlm_on else cfg.text.aug_mask_prob
                tok2, sel = L.mask_tokens(b["tok"], p, self.vocab_size, protect=self.neg_ids,
                                          bert=False, gen=self.gen)
            o2 = model.forward_affect(b, feat_pad=pad2, drop_text=drop_t, tok=tok2)
            out["cons"] = L.consistency_loss(o1["s"], o2["s"], lc.var_gamma)
            if mlm_on:
                out["mlm"] = self.mlm_loss(o2["text_h"], b["tok"], sel)
        if "xview" in objectives:
            dec = model.decode(o1, b)
            out["xview"], parts = L.xview_loss(dec, x, b["fam"], model.target_idx,
                                               lc.huber_delta)
            stats.update({f"xv_{k}": float(v) for k, v in parts.items()})
        if "rank" in objectives:
            rl, accs = [], []
            for a in range(2):
                srcs, rel = self.pref_sources(b, a)
                i, j, q, c = L.batch_preferences(srcs, rel, b["dupw"], b["src"],
                                                 lc.pref_temperature, lc.pref_min_conf,
                                                 lc.pref_min_sources, lc.max_pairs, self.gen)
                r = L.rank_loss(o1["s"][:, a], i, j, q, c)
                if o2 is not None:
                    r = 0.5 * (r + L.rank_loss(o2["s"][:, a], i, j, q, c))
                rl.append(r)
                accs.append(L.pair_accuracy(o1["s"][:, a].detach(), i, j, q, c))
                stats[f"pairs_{'VA'[a]}"] = len(i)
            out["rank"] = rl[0] + rl[1]
            stats.update(acc_V=accs[0], acc_A=accs[1])
        if "var" in objectives:
            out["var"] = L.variance_loss([o1["val"], o1["aro"], o1["ctx"]], o1["s"],
                                         lc.var_gamma)
        stats["std_sV"], stats["std_sA"] = (float(v) for v in o1["s"].detach().std(0))
        return out, stats

    def total(self, parts: dict) -> torch.Tensor:
        lam = {k: getattr(self.cfg.loss, k) for k in parts}
        tot = 0.0
        for k, v in parts.items():
            val = float(v.detach())
            # hinge / agreement losses can reach 0: dividing them by their running value
            # would blow their gradient up, so they keep their raw weight
            if self.cfg.loss.balance == "ema" and k in EMA_BALANCED:
                self.ema[k] = val if k not in self.ema else 0.98 * self.ema[k] + 0.02 * val
                tot = tot + lam[k] * v / max(self.ema[k], 1e-3)
            else:
                tot = tot + lam[k] * v
        return tot

    def grad_norms(self, parts: dict) -> dict:
        """Norm of each weighted objective's gradient over all parameters (monitoring)."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        out = {}
        for k, v in parts.items():
            w = getattr(self.cfg.loss, k) / (max(self.ema.get(k, 1.0), 1e-3)
                                             if self.cfg.loss.balance == "ema"
                                             and k in EMA_BALANCED else 1.0)
            g = torch.autograd.grad(w * v, params, retain_graph=True, allow_unused=True)
            sq = [(x.float() ** 2).sum() for x in g if x is not None]
            out[f"g_{k}"] = float(torch.sqrt(torch.stack(sq).sum())) if sq else 0.0
        return out

    # ---- loop -----------------------------------------------------------------------------
    def fit(self) -> None:
        tc = self.cfg.train
        steps = {"ssl": tc.steps_ssl, "xview": tc.steps_xview, "affect": tc.steps_affect}
        decay = [p for n, p in self.model.named_parameters() if p.ndim >= 2 and "emb" not in n]
        other = [p for n, p in self.model.named_parameters() if not (p.ndim >= 2
                                                                      and "emb" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.wd},
                                 {"params": other, "weight_decay": 0.0}], lr=tc.lr)
        scaler = torch.amp.GradScaler(enabled=self.amp == torch.float16)
        stream = self.batch_stream(self.tr, tc.seed)
        t0 = time.perf_counter()
        for phase in PHASES:
            n = steps[phase]
            obj = PHASE_OBJ[phase] & set(self.cfg.objectives)
            if n <= 0 or not obj:
                continue
            self.log(f"== phase {phase}: {n} steps, objectives {sorted(obj)} ==")
            warm = max(1, int(tc.warmup_frac * n))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, n=n, w=warm: (
                (s + 1) / w if s < w else tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (
                    1 + math.cos(math.pi * (s - w) / max(1, n - w)))))
            self.ema = {}
            for k in range(n):
                self.model.train()
                for _ in range(tc.accum):
                    b = next(stream)
                    with torch.autocast(self.device.type, dtype=self.amp,
                                        enabled=self.amp is not None):
                        parts, stats = self.losses(b, obj)
                        monitor = (k + 1) % tc.eval_every == 0
                        gn = self.grad_norms(parts) if monitor else {}
                        loss = self.total(parts) / tc.accum
                    scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                self.step += 1
                if (k + 1) % tc.log_every == 0 or k == 0 or gn:
                    rec = {"phase": phase, "step": self.step, "t": round(time.perf_counter()
                                                                          - t0, 1),
                           "lr": sched.get_last_lr()[0], "grad_norm": float(norm),
                           **{k2: round(float(v.detach()), 4) for k2, v in parts.items()},
                           **{k2: round(v, 4) for k2, v in stats.items()}, **gn}
                    self.history.append(rec)
                    self.log(" ".join(f"{k2}={v:.4g}" if isinstance(v, float) else f"{k2}={v}"
                                      for k2, v in rec.items()))
                if (k + 1) % tc.ckpt_every == 0:
                    self.save("last")
            self.save(phase)
            self.log(f"phase {phase} done ({time.perf_counter() - t0:.0f}s): "
                     + json.dumps(self.validate(phase)))
        self.save("final")
        (self.run_dir / "history.json").write_text(json.dumps(self.history))

    def save(self, tag: str) -> None:
        torch.save({"model": self.model.state_dict(), "cfg": self.cfg.to_dict(),
                    "meta": self.meta, "step": self.step,
                    "vocab_meta": getattr(self, "vocab_meta", None)},
                   self.run_dir / f"ckpt_{tag}.pt")

    # ---- internal validation (held-out speeches, grouped split) ----------------------------
    @torch.no_grad()
    def validate(self, phase: str) -> dict:
        from hparis.hmvat.evaluate import holdout_metrics

        res = holdout_metrics(self, phase)
        (self.run_dir / f"val_{phase}.json").write_text(json.dumps(res, indent=1))
        return res


def load_model(ckpt_path: Path, device: str = "cpu"):
    """-> (model in eval mode, cfg, meta)."""
    from hparis.hmvat.config import from_dict

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = from_dict(ck["cfg"])
    vs = ck["vocab_meta"]["size"] if cfg.text.enabled and ck.get("vocab_meta") else 0
    model = HMVAT(cfg, ck["meta"], vs)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck["meta"]


def set_threads(n: int) -> None:
    if n:
        torch.set_num_threads(n)
        os.environ["OMP_NUM_THREADS"] = str(n)


__all__ = ["PHASES", "Trainer", "eval_batches", "load_model", "tk"]
