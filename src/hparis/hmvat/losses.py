# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT objectives and masking.

L = l1 L_mfm + l2 L_mlm + l3 L_xview + l4 L_rank + l5 L_cons + l6 L_var

- L_mfm   Huber on ~30 % masked observed features, plus whole-group masking (a family is
          hidden, so it must be rebuilt from the OTHER families, not from its own redundant
          statistics); missing values are never targets.
- L_mlm   cross-entropy on 15 % masked text tokens (80 % [MASK], 10 % random, 10 % kept).
- L_xview Huber of the cross-view decoders and of the one-factor decoder, computed on the
          blind pass (teachers absent from the inputs), masked where the target is missing.
- L_rank  confidence-weighted pairwise logistic loss on in-batch preferences (same
          parliament, similar length): soft label q = P(i > j), weight c.
- L_cons  agreement of the standardised scores of two perturbed blind passes.
- L_var   VICReg-style hinge on the batch std of the [VAL]/[ARO]/[CTX] dimensions and of the
          two scores (anti-collapse). No decorrelation between V and A is imposed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from hparis.hmvat import tokenize as tk


def huber_masked(pred, target, mask, delta: float = 1.0):
    mask = mask & torch.isfinite(target)
    if not mask.any():
        return pred.sum() * 0.0
    t = torch.where(mask, target, pred.detach())
    loss = F.huber_loss(pred, t, reduction="none", delta=delta)
    return (loss * mask).sum() / mask.sum()


def mfm_mask(x_scalar, gid, n_groups: int, ratio: float, group_prob: float,
             gen: torch.Generator | None = None):
    """(scalar mask (B, n), glove mask (B,)): random observed features + one whole group
    (glove counts as group id n_groups) for a share `group_prob` of the samples."""
    B, n = x_scalar.shape
    dev = x_scalar.device
    obs = torch.isfinite(x_scalar)
    m = (torch.rand(B, n, generator=gen, device=dev) < ratio) & obs
    pick = torch.randint(0, n_groups + 1, (B,), generator=gen, device=dev)
    use = torch.rand(B, generator=gen, device=dev) < group_prob
    m = m | (use.unsqueeze(1) & gid.unsqueeze(0).eq(pick.unsqueeze(1)) & obs)
    return m, use & pick.eq(n_groups)


def mask_tokens(tok, prob: float, vocab_size: int, protect: torch.Tensor | None = None,
                bert: bool = True, gen: torch.Generator | None = None):
    """-> (masked tokens, target positions). Never touches PAD / CLS; `protect` ids
    (negations) are never selected. bert=False: [MASK] only (consistency view)."""
    real = tok.ge(tk.N_SPECIAL) | tok.eq(tk.UNK)
    if protect is not None and protect.numel():
        real = real & ~torch.isin(tok, protect)
    sel = (torch.rand(tok.shape, generator=gen, device=tok.device) < prob) & real
    out = tok.clone()
    if not bert:
        return out.masked_fill(sel, tk.MASK), sel
    r = torch.rand(tok.shape, generator=gen, device=tok.device)
    out = torch.where(sel & (r < 0.8), torch.full_like(tok, tk.MASK), out)
    rnd = torch.randint(tk.N_SPECIAL, vocab_size, tok.shape, generator=gen, device=tok.device)
    out = torch.where(sel & (r >= 0.8) & (r < 0.9), rnd, out)
    return out, sel


def batch_preferences(src_scores, rel, dupw, group, temperature: float = 1.0,
                      min_conf: float = 0.05, min_sources: int = 1, max_pairs: int = 4096,
                      gen: torch.Generator | None = None):
    """In-batch soft preferences for ONE axis (CPAR V2 rule, vectorised).

    src_scores: (B, S) source scores (NaN = unavailable); rel: (B, S) reliabilities.
    q = sum u_s sigmoid(d_s / T) / sum u_s with u_s = min(rel_i, rel_j); confidence
    c = (1 - disagreement) * availability * (0.25 + 0.75 |2q - 1|) * sqrt(dupw_i dupw_j).
    A source is decisive when |2 q_s - 1| > 0.2. Returns (i, j, q, c)."""
    B, S = src_scores.shape
    i, j = torch.triu_indices(B, B, 1, device=src_scores.device)
    same = group[i].eq(group[j])
    i, j = i[same], j[same]
    d = src_scores[i] - src_scores[j]
    ok = torch.isfinite(d)
    qf = torch.sigmoid(torch.nan_to_num(d) / temperature)
    u = torch.where(ok, torch.minimum(rel[i], rel[j]), torch.zeros_like(d))
    den = u.sum(1)
    q = torch.where(den > 0, (u * qf).sum(1) / den.clamp(min=1e-12), torch.full_like(den, .5))
    s = (u * (2 * qf - 1)).sum(1)
    sabs = (u * (2 * qf - 1).abs()).sum(1)
    disagree = torch.where(den > 0, (sabs - s.abs()) / den.clamp(min=1e-12),
                           torch.ones_like(den))
    c = (1 - disagree) * (den / S) * (0.25 + 0.75 * (2 * q - 1).abs())
    c = (c * torch.sqrt(dupw[i] * dupw[j])).clamp(0, 1)
    decisive = (ok & ((2 * qf - 1).abs() > 0.2)).sum(1)
    keep = (c >= min_conf) & (decisive >= min_sources)
    i, j, q, c = i[keep], j[keep], q[keep], c[keep]
    if len(i) > max_pairs:
        pick = torch.multinomial(c, max_pairs, replacement=False, generator=gen)
        i, j, q, c = i[pick], j[pick], q[pick], c[pick]
    return i, j, q, c


def rank_loss(s, i, j, q, c):
    """Confidence-weighted soft pairwise logistic loss, normalised by sum(c)."""
    if len(i) == 0:
        return s.sum() * 0.0
    dlt = s[i] - s[j]
    return (c * (F.softplus(dlt) - q * dlt)).sum() / c.sum().clamp(min=1e-6)


def pair_accuracy(s, i, j, q, c) -> float:
    if len(i) == 0:
        return float("nan")
    hard = q.ne(0.5)
    agree = ((s[i] - s[j]) > 0).eq(q > 0.5) & hard
    return float((agree.float() * c).sum() / (c * hard).sum().clamp(min=1e-9))


def consistency_loss(s1, s2, floor: float = 1.0):
    """MSE of the two passes, standardised by max(std of the scores, floor).

    Scale-free above the floor. The floor (= the variance target) matters: dividing by the
    current std alone makes the gradient grow like 1/std^2 when the scores shrink, so after
    clipping it dominates every other objective and drives a collapse (first T5 run: std
    0.43 -> 0.006, grad norm 114, docs/HMVAT.md section 8)."""
    sd = s1.detach().std(0).clamp(min=floor)
    return (((s1 - s2) / sd) ** 2).mean()


def variance_loss(latents: list, scores, gamma: float = 1.0):
    out = scores.new_zeros(())
    for z in latents:   # LayerNorm-ed vectors: half the target spread per dimension
        out = out + F.relu(0.5 * gamma - torch.sqrt(z.float().var(0) + 1e-4)).mean()
    out = out + F.relu(gamma - torch.sqrt(scores.float().var(0) + 1e-4)).mean()
    return out


def xview_loss(dec: dict, x, fam, target_idx: dict, delta: float = 1.0):
    """Huber of the cross-view decoders (targets = teacher columns, robust z) and of the
    one-factor decoder (targets = the 6 family scores). Returns (total, parts)."""
    parts = {}
    for k in ("valence", "arousal", "dominance"):
        t = x[:, target_idx[k]]
        parts[k] = huber_masked(dec[k], t, torch.isfinite(t), delta)
    parts["family"] = huber_masked(dec["family"], fam, torch.isfinite(fam), delta)
    total = parts["valence"] + parts["arousal"] + 0.5 * parts["dominance"] + parts["family"]
    return total, parts
