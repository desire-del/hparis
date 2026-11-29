# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT inference: batched by length (one batch at a time on the device), optional view
dropping for the robustness checks, and the MFM-imputation score of variant T1."""
from __future__ import annotations

import numpy as np
import torch

from hparis.hmvat import views
from hparis.hmvat.data import SplitData, collate, eval_batches

DROPS = ("none", "text", "glove", "rhet", "random20", "features")


def to_tensors(nb: dict, perm: np.ndarray, device) -> dict:
    b = {"x": torch.from_numpy(nb["x"][:, perm]).to(device)}
    for k in ("src", "fam", "rel", "dupw", "nuis", "tok", "chunk_owner", "chunk_pos",
              "chunk_ntok", "chunk_map"):
        if k in nb:
            b[k] = torch.from_numpy(np.ascontiguousarray(nb[k])).to(device)
    return b


def column_perm(model, meta: dict) -> np.ndarray:
    cols = meta["cols"]
    return np.array([cols.index(c) for c in model.col_order])


def _drop_pad(model, B: int, drop: str, device, gen):
    T = len(model.blind_keep)
    pad = torch.zeros(B, T, dtype=torch.bool, device=device)
    if drop == "glove":
        pad[:, T - model.feat.n_glove_tokens:] = True
    elif drop == "rhet":
        rh = [k for k, g in enumerate(model.group_names) if g.startswith("rhet")]
        pad |= torch.isin(model.blind_group, torch.tensor(rh, device=device)).unsqueeze(0)
    elif drop == "features":            # text only: every feature token but CLS_F
        pad[:, 1:] = True
    elif drop == "random20":
        pad = torch.rand(B, T, generator=gen, device=device) < 0.2
        pad[:, :2] = False
    return pad if pad.any() else None


@torch.no_grad()
def impute_score(model, b: dict) -> torch.Tensor:
    """T1 score: mask every teacher column, rebuild it with the MFM decoders, then take the
    CPAR family formula on the rebuilt values: s_axis = mean(LC, R), LC = mean(L, C)."""
    teach = set(model.meta_teacher)
    tpos = torch.tensor([c in teach for c in model.scalar_cols], device=b["x"].device)
    xs = b["x"][:, :len(model.scalar_cols)]
    m = tpos.unsqueeze(0).expand_as(xs)
    h = model.feat(b["x"], b["src"], mfm_mask=m)
    xs_hat, _ = model.feat.reconstruct(h)
    z = torch.where(m, xs_hat, torch.nan_to_num(xs))
    fam = []
    for _, _, idx, signs in views.family_members(model.scalar_cols):
        fam.append((z[:, idx] * torch.from_numpy(signs).to(z.device)).mean(1))
    f = torch.stack(fam, 1)                                     # [L_V,C_V,R_V,L_A,C_A,R_A]
    sv = 0.5 * (0.5 * (f[:, 0] + f[:, 1]) + f[:, 2])
    sa = 0.5 * (0.5 * (f[:, 3] + f[:, 4]) + f[:, 5])
    return torch.stack([sv, sa], 1)


@torch.no_grad()
def predict(model, meta: dict, data: SplitData, chunk_len: int, rows=None, batch: int = 512,
            device="cpu", drop: str = "none", score: str = "heads", latents: bool = False,
            seed: int = 0) -> dict:
    """Scores (len(rows), 2) in the order of `rows` (default: all rows of the split)."""
    model.eval()
    model.meta_teacher = meta["teacher"]
    rows = data.rows if rows is None else np.asarray(rows)
    where = {r: k for k, r in enumerate(rows)}
    perm = column_perm(model, meta)
    S = np.zeros((len(rows), 2), np.float32)
    lat = np.zeros((len(rows), 3, model.cfg.model.d), np.float32) if latents else None
    gen = torch.Generator(device=device).manual_seed(seed)
    for idx in eval_batches(data, batch, rows):
        b = to_tensors(collate(data, idx, chunk_len), perm, device)
        pos = np.fromiter((where[i] for i in idx), np.int64, len(idx))
        if score == "mfm_impute":
            S[pos] = impute_score(model, b).float().cpu().numpy()
            continue
        drop_t = (torch.ones(len(idx), dtype=torch.bool, device=device)
                  if drop == "text" else None)
        o = model.forward_affect(b, feat_pad=_drop_pad(model, len(idx), drop, device, gen),
                                 drop_text=drop_t)
        S[pos] = o["s"].float().cpu().numpy()
        if latents:
            lat[pos] = torch.stack([o["val"], o["aro"], o["ctx"]], 1).float().cpu().numpy()
    return {"s": S, "latents": lat, "rows": rows}
