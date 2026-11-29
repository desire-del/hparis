# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Label-free evaluation of HMVAT. None of these numbers estimates the leaderboard CCC.

Held-out speeches (grouped split, never trained on):
  - masked feature reconstruction (random 30 % and whole-group masking), R2 per group;
  - cross-view generalisation: R2 of the family scores / teacher columns from the blind pass;
  - agreement with the retained in-batch preferences (confidence-weighted pair accuracy);
  - collapse: score std, per-dimension std and effective rank of [VAL]/[ARO]/[CTX];
  - redundancy: corr(s_V, s_A), linear R2 of [ARO] from [VAL] and of [CTX] from both.
Test speeches (features only):
  - chamber-reaction AUC (reactions are never inputs nor supervision; valid proxy for
    arousal only, it ranks valence files backwards, docs/CPAR_V2.md);
  - correlation with reference files used for reading only (M1 = EmoBank, xview, textlex);
  - distribution per parliament, length correlation, share of variance from formulas;
  - stability across seeds and robustness to dropping a view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from hparis.hmvat import losses as L
from hparis.hmvat.data import collate, train_batches


def r2(pred: np.ndarray, target: np.ndarray) -> float:
    m = np.isfinite(target)
    if m.sum() < 10:
        return float("nan")
    t, p = target[m], pred[m]
    return float(1 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12))


def effective_rank(z: np.ndarray) -> float:
    z = z - z.mean(0)
    ev = np.linalg.svd(z, compute_uv=False) ** 2
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def linear_r2(x: np.ndarray, y: np.ndarray) -> float:
    """Out-of-sample R2 (half split) of y (n, k) from x (n, d) by least squares."""
    n = len(x) // 2
    X = np.c_[x, np.ones(len(x))]
    beta, *_ = np.linalg.lstsq(X[:n], y[:n], rcond=None)
    res = y[n:] - X[n:] @ beta
    return float(1 - (res ** 2).sum() / ((y[n:] - y[n:].mean(0)) ** 2).sum())


@torch.no_grad()
def holdout_metrics(tr, phase: str, n_batches: int = 40) -> dict:
    model, cfg = tr.model, tr.cfg
    model.eval()
    rng = np.random.default_rng(123)
    gen = torch.Generator(device=tr.device).manual_seed(123)
    stream = train_batches(tr.va, cfg.train.batch, cfg.train.length_buckets, rng)
    groups = model.group_names
    acc = {"mfm_true": [], "mfm_pred": [], "mfm_gid": [], "mfm_kind": [], "fam_t": [],
           "fam_p": [], "s": [], "lat": [], "pairs": {0: [], 1: []}, "dec": {}}
    obj = set(cfg.objectives)
    affect = phase != "ssl" and bool(obj & {"xview", "rank"})
    for _ in range(n_batches):
        b = tr.tensors(collate(tr.va, next(stream), cfg.text.chunk_len))
        xs = b["x"][:, :tr.n_scalar]
        for kind, (ratio, gp) in {"random": (0.3, 0.0), "group": (0.0, 1.0)}.items():
            m, gm = L.mfm_mask(xs, model.feat.gid, tr.n_groups, ratio, gp, gen)
            xs_hat, _ = model.feat.reconstruct(model.feat(b["x"], b["src"], m, gm))
            sel = m.cpu().numpy()
            acc["mfm_true"].append(xs.cpu().numpy()[sel])
            acc["mfm_pred"].append(xs_hat.float().cpu().numpy()[sel])
            acc["mfm_gid"].append(np.broadcast_to(model.feat.gid.cpu().numpy(), sel.shape)[sel])
            acc["mfm_kind"].append(np.full(sel.sum(), kind == "group"))
        if not affect:
            continue
        o = model.forward_affect(b)
        dec = model.decode(o, b)
        acc["fam_t"].append(b["fam"].cpu().numpy())
        acc["fam_p"].append(dec["family"].float().cpu().numpy())
        for k in ("valence", "arousal", "dominance"):
            t = b["x"][:, model.target_idx[k]].cpu().numpy()
            acc["dec"].setdefault(k, []).append((t, dec[k].float().cpu().numpy()))
        acc["s"].append(o["s"].float().cpu().numpy())
        acc["lat"].append(torch.stack([o["val"], o["aro"], o["ctx"]], 1).float().cpu().numpy())
        for a in range(2):
            srcs, rel = tr.pref_sources(b, a)
            i, j, q, c = L.batch_preferences(srcs, rel, b["dupw"], b["src"],
                                             cfg.loss.pref_temperature, cfg.loss.pref_min_conf,
                                             cfg.loss.pref_min_sources, 100000, gen)
            acc["pairs"][a].append((L.pair_accuracy(o["s"][:, a], i, j, q, c),
                                    float(c[q.ne(0.5)].sum())))
    out: dict = {"phase": phase}
    t, p = np.concatenate(acc["mfm_true"]), np.concatenate(acc["mfm_pred"])
    g, kind = np.concatenate(acc["mfm_gid"]), np.concatenate(acc["mfm_kind"])
    for k_name, km in (("random", ~kind), ("group", kind)):
        out[f"mfm_r2_{k_name}"] = {gn: round(r2(p[km & (g == gi)], t[km & (g == gi)]), 3)
                                   for gi, gn in enumerate(groups)}
        out[f"mfm_huber_{k_name}"] = round(float(np.mean(
            np.where(np.abs(t[km] - p[km]) < 1, 0.5 * (t[km] - p[km]) ** 2,
                     np.abs(t[km] - p[km]) - 0.5))), 4)
    if not affect:
        return out
    ft, fp = np.concatenate(acc["fam_t"]), np.concatenate(acc["fam_p"])
    out["xview_r2_family"] = {n: round(r2(fp[:, k], ft[:, k]), 3)
                              for k, n in enumerate(tr.meta["family_names"])}
    for k, lst in acc["dec"].items():
        tt, pp = np.concatenate([a for a, _ in lst]), np.concatenate([b_ for _, b_ in lst])
        out[f"xview_r2_{k}_mean"] = round(float(np.nanmean(
            [r2(pp[:, j], tt[:, j]) for j in range(tt.shape[1])])), 3)
    s, lat = np.concatenate(acc["s"]), np.concatenate(acc["lat"])
    for a, ax in enumerate("VA"):
        accs = [(x, w) for x, w in acc["pairs"][a] if np.isfinite(x) and w > 0]
        out[f"pair_acc_{ax}"] = round(float(np.average([x for x, _ in accs], weights=[
            w for _, w in accs])), 4) if accs else None
        out[f"std_s{ax}"] = round(float(s[:, a].std()), 4)
        out[f"corr_s{ax}_fam"] = {n: round(float(pd.Series(s[:, a]).corr(pd.Series(ft[:, k]))),
                                           3) for k, n in enumerate(tr.meta["family_names"])}
    out["corr_sV_sA"] = round(float(np.corrcoef(s[:, 0], s[:, 1])[0, 1]), 3)
    out.update(latent_report(lat))
    return out


def latent_report(lat: np.ndarray) -> dict:
    """Collapse and redundancy diagnostics of the [VAL]/[ARO]/[CTX] outputs (n, 3, d)."""
    out = {}
    for k, name in enumerate(("VAL", "ARO", "CTX")):
        z = lat[:, k]
        out[f"{name}_min_dim_std"] = round(float(z.std(0).min()), 4)
        out[f"{name}_eff_rank"] = round(effective_rank(z), 1)
    out["R2_ARO_from_VAL"] = round(linear_r2(lat[:, 0], lat[:, 1]), 3)
    out["R2_CTX_from_VAL_ARO"] = round(linear_r2(np.c_[lat[:, 0], lat[:, 1]], lat[:, 2]), 3)
    return out


def test_report(s: np.ndarray, test: pd.DataFrame, refs: dict[str, np.ndarray]) -> dict:
    """External, label-free diagnostics of one (n, 2) score matrix aligned with `test`."""
    from hparis.validity import reaction_report

    out = {}
    src = test["source"].to_numpy()
    formula = test["is_formula"].to_numpy() == 1
    for a, ax in enumerate("VA"):
        x = s[:, a]
        z = (x - x.mean()) / (x.std() or 1)
        rr = reaction_report(x, test)
        out[f"{ax}_auc_any_bal"] = round(rr["auc_any_bal"], 4)
        for k, v in refs.items():
            if v is not None and v.shape[1] > a:
                out[f"{ax}_corr_{k}"] = round(float(np.corrcoef(x, v[:, a])[0, 1]), 3)
        out[f"{ax}_corr_len"] = round(float(np.corrcoef(x, test["log_n_words"])[0, 1]), 3)
        out[f"{ax}_src_mean_z"] = {k: round(float(z[src == k].mean()), 2) for k in np.unique(src)}
        out[f"{ax}_src_std_z"] = {k: round(float(z[src == k].std()), 2) for k in np.unique(src)}
        out[f"{ax}_formula_var_share"] = round(float((z[formula] ** 2).sum() / (z ** 2).sum()), 3)
        out[f"{ax}_skew"] = round(float(pd.Series(x).skew()), 2)
    out["corr_V_A"] = round(float(np.corrcoef(s[:, 0], s[:, 1])[0, 1]), 3)
    return out


def stability(scores: list[np.ndarray]) -> dict:
    """Mean pairwise Pearson correlation between runs (seeds), per axis."""
    out = {}
    for a, ax in enumerate("VA"):
        c = [np.corrcoef(scores[i][:, a], scores[j][:, a])[0, 1]
             for i in range(len(scores)) for j in range(i + 1, len(scores))]
        out[f"{ax}_seed_corr"] = round(float(np.mean(c)), 3) if c else None
    return out
