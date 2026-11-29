# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""CPAR V2 experiments (hparis.cpar, hparis.rankmodel, hparis.validity). One model per axis.

    python scripts/cpar.py cache            # grouped split + k-NN pairs -> data/processed/cpar/
    python scripts/cpar.py diag             # family redundancy, pair coverage, direct baselines
    python scripts/cpar.py run A0 A10 A12   # variants of CONFIGS; one result line each

Split: 5 % of the train speeches by hash of the normalised text (all copies of a text on the
same side), done before the pairs; pairs never cross the split. Per run, saved to
reports/cpar/results.jsonl (rendered in reports/cpar_results.md): configuration, inputs,
supervision, pair counts, preference / confidence distributions, train / val loss, val
accuracy, leave-one-view-out concordance, reaction validity on test, correlations, score
distribution, time, seed. Submission: the modelled axis on the target scale of the scored
files, the other axis copied from the reference file (so its CCC is already known).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from hparis import config
from hparis.columns import allowed_numeric_columns
from hparis.cpar import (
    V1_EXPERTS,
    VIEWS,
    direct_score,
    duplicate_weight,
    family_scores,
    family_weights,
    grouped_split,
    input_columns,
    partial_rank_corr,
    reliability,
    soft_preferences,
)
from hparis.data import load
from hparis.rankmodel import RankMLP, knn_pairs, vote
from hparis.validity import RESERVED, reaction_report

ID, TARGETS = config.ID_COL, config.TARGETS
AXIS_T = {"valence": TARGETS[0], "arousal": TARGETS[1]}
CACHE = config.DATA_PROCESSED / "cpar"
OUT = config.ROOT / "reports" / "cpar"
REF_FILE = "ref_xviewV_m1A_20261128_1908.csv"   # V: rank_xview (0.49), A: m1_affect (0.34)
TARGET_SCALE = {"valence": (0.491, 0.083), "arousal": (0.4591, 0.0566)}
READ_ONLY_REFS = ("m1_affect_20261128_1531.csv", "rank_xview_20261128_1850.csv")

# sup: 'v1' (V1 experts) or family letters; prefs: hard | soft; w: family weights (soft);
# inputs: view letters, 'all' or 'v1xview'; lam: group (parliament) anchor weight.
CONFIGS = {
    "A0": {"axis": "arousal", "sup": "v1", "prefs": "hard", "inputs": "v1xview"},
    "A10": {"axis": "arousal", "sup": "L", "prefs": "hard", "inputs": "CRG"},
    "A11": {"axis": "arousal", "sup": "C", "prefs": "hard", "inputs": "LRG"},
    "A12": {"axis": "arousal", "sup": "L", "prefs": "soft", "inputs": "CRG"},
    "A13": {"axis": "arousal", "sup": "C", "prefs": "soft", "inputs": "LRG"},
    "A3s": {"axis": "arousal", "sup": "R", "prefs": "soft", "inputs": "LCG"},
    "A4s": {"axis": "arousal", "sup": "LC", "prefs": "soft", "inputs": "RG"},
    "A5s": {"axis": "arousal", "sup": "LR", "prefs": "soft", "inputs": "CG"},
    "A6s": {"axis": "arousal", "sup": "CR", "prefs": "soft", "inputs": "LG"},
    "A8s": {"axis": "arousal", "sup": "LCR", "prefs": "soft", "w": "uniform", "inputs": "G"},
    "A7s": {"axis": "arousal", "sup": "LCR", "prefs": "soft", "inputs": "all"},
    "V10": {"axis": "valence", "sup": "v1", "prefs": "hard", "inputs": "v1xview"},
    "V11": {"axis": "valence", "sup": "LCR", "prefs": "soft", "w": "uniform", "inputs": "G"},
    "V12q": {"axis": "valence", "sup": "LCR", "prefs": "soft", "w": "quality", "inputs": "G"},
    "V12t": {"axis": "valence", "sup": "LCR", "prefs": "soft", "w": "triad", "inputs": "G"},
    # leave-one-view-out (R reserved: out of supervision and inputs) to compare preferences
    "VoR_hard": {"axis": "valence", "sup": "LC", "prefs": "hard", "inputs": "G"},
    "VoR_soft": {"axis": "valence", "sup": "LC", "prefs": "soft", "w": "uniform", "inputs": "G"},
    "VoL_soft": {"axis": "valence", "sup": "CR", "prefs": "soft", "w": "uniform", "inputs": "G"},
    "VoL_hard": {"axis": "valence", "sup": "CR", "prefs": "hard", "inputs": "G"},
    "V14": {"axis": "valence", "sup": "LCR", "prefs": "soft", "w": "uniform", "inputs": "G", "lam": 0.05},
    "A14g": {"axis": "arousal", "sup": "L", "prefs": "soft", "inputs": "CRG", "lam": 0.05},
    "X2": {"axis": "both", "sup": "v1", "prefs": "hard", "inputs": "v1xview"},  # 2-output ablation
}


T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.0f}s] {msg}", flush=True)


def robust_scaler(x: np.ndarray):
    med = np.nanmedian(x, axis=0)
    q1, q3 = np.nanpercentile(x, [25, 75], axis=0)
    sd = np.nanstd(x, axis=0)
    s = np.where(q3 - q1 > 0, (q3 - q1) / 1.349, np.where(sd > 0, sd, 1.0))
    return lambda z: np.clip(np.nan_to_num((z - med) / s), -5, 5).astype(np.float32)


def load_frames():
    test = load(config.TEST_PREP)
    allowed = allowed_numeric_columns(test)
    extra = [c for c in RESERVED if c in test.columns and c not in allowed]
    train = load(config.TRAIN_PREP, columns=["source", "text_norm", *allowed, *extra])
    split = np.load(CACHE / "split.npz")["is_val"]
    tr = train[~split].drop(columns="text_norm").reset_index(drop=True)
    va = train[split].drop(columns="text_norm").reset_index(drop=True)
    return tr, va, test, allowed


def cmd_cache(args) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    train = load(config.TRAIN_PREP, columns=["source", "text_norm",
                                             *[f"glove_mean_{k:02d}" for k in range(50)]])
    is_val = grouped_split(train["text_norm"])
    np.savez(CACHE / "split.npz", is_val=is_val)
    log(f"split: {is_val.sum():,} val / {(~is_val).sum():,} train speeches (grouped by text)")
    glove = [f"glove_mean_{k:02d}" for k in range(50)]
    for name, part in (("train", train[~is_val]), ("val", train[is_val])):
        i, j = knn_pairs(part[glove].to_numpy(np.float32), args.k, part["source"].to_numpy())
        np.savez(CACHE / f"pairs_{name}.npz", i=i.astype(np.int32), j=j.astype(np.int32))
        log(f"{name}: {len(i):,} intra-parliament pairs (k={args.k})")


def hard_prefs(df, axis, sup, i, j):
    members = V1_EXPERTS[axis] if sup == "v1" else [m for f in sup for m in VIEWS[axis][f][1]]
    keep, r, c = vote(df[[m for m, _ in members]].to_numpy(np.float32),
                      np.array([s for _, s in members], np.float32), i, j, 0.25, 3, 0.8)
    return keep, ((r + 1) / 2).astype(np.float32), c.astype(np.float32)


def build_prefs(cfg, axis, df, fam, i, j, weights):
    if cfg["prefs"] == "hard":
        return hard_prefs(df, axis, cfg["sup"], i, j)
    w = {f: weights[f] for f in cfg["sup"]}
    return soft_preferences(fam, reliability(df), duplicate_weight(df), i, j, w)


def qdist(x):
    return [round(float(v), 3) for v in np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])]


def family_concordance(score, fam, rel, i, j, gap=0.5):
    """Weighted share of clear family preferences (|gap| std) reproduced by the score."""
    out = {}
    for f in fam:
        d = fam[f].to_numpy()[i] - fam[f].to_numpy()[j]
        m = np.isfinite(d) & (np.abs(d) > gap)
        w = np.minimum(rel[f][i], rel[f][j])[m]
        agree = np.sign(score[i[m]] - score[j[m]]) == np.sign(d[m])
        out[f] = round(float(np.average(agree, weights=w)), 4) if m.any() else None
    return out


def score_stats(x, src):
    z = (x - x.mean()) / x.std()
    return {"skew": round(float(stats.skew(x)), 3), "kurt": round(float(stats.kurtosis(x)), 3),
            "z_p01_p99": [round(float(v), 2) for v in np.quantile(z, [0.01, 0.99])],
            "src_z": pd.Series(z).groupby(src).mean().round(3).to_dict()}


def write_submission(name, axis, scores_by_axis, test_ids):
    ref = pd.read_csv(config.SUBMISSIONS_DIR / REF_FILE)
    assert (ref[ID].to_numpy() == test_ids).all(), "ids differ from reference"
    sub = ref.copy()
    for ax, x in scores_by_axis.items():
        mu, sd = TARGET_SCALE[ax]
        sub[AXIS_T[ax]] = mu + sd * (x - x.mean()) / x.std()
    assert np.isfinite(sub[TARGETS].to_numpy()).all()
    path = config.SUBMISSIONS_DIR / f"cpar_{name}_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    return path.name


def reference_corrs(x, axis, test, refs):
    t = AXIS_T[axis]
    out = {"nrc": round(float(np.corrcoef(x, test[f"nrc_{axis[0].upper()}_mean"])[0, 1]), 3)}
    for k, df in refs.items():
        out[k] = round(float(np.corrcoef(x, df[t])[0, 1]), 3)
    return out


def append_result(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.jsonl", "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
    render_table()


def render_table() -> None:
    with open(OUT / "results.jsonl") as fh:
        rows = [json.loads(line) for line in fh]
    cols = ["id", "axis", "model", "sup", "prefs", "inputs", "n_inputs", "pairs_kept",
            "val_acc", "lovo", "auc_any_bal", "nconc_any", "corr", "file"]
    lines = ["# CPAR V2 results (generated by scripts/cpar.py, do not edit)", "",
             ("auc_any_bal: reaction AUC on test, equal weight per parliament (arousal proxy, "
             "meta-validated on 4 scored files; not valid for valence). lovo: concordance with "
             "families out of supervision AND inputs. corr: test correlations (reading only)."), "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |")
    (config.ROOT / "reports" / "cpar_results.md").write_text("\n".join(lines) + "\n")


def cmd_diag(args) -> None:
    tr, _va, test, _allowed = load_frames()
    tp = np.load(CACHE / "test_pairs_k10.npz")
    refs = {k.split("_2026")[0]: pd.read_csv(config.SUBMISSIONS_DIR / k) for k in READ_ONLY_REFS}
    pi = np.load(CACHE / "pairs_train.npz")
    i, j = pi["i"], pi["j"]
    n_comp, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)),
                                                  shape=(len(tr), len(tr))), directed=False)
    log(f"k-NN graph (train): {n_comp:,} components, largest {np.bincount(lab).max() / len(tr):.1%}")
    for axis in ("arousal", "valence"):
        fam_tr, fam_te = family_scores(tr, axis), family_scores(test, axis, ref=tr)
        print(f"\n== {axis}: partial Spearman between families (length removed) ==")
        print(partial_rank_corr(fam_tr, tr["log_n_words"].to_numpy()).round(3).to_string())
        for f, (_, members) in VIEWS[axis].items():
            r = tr[[m for m, _ in members]].rank().corr().to_numpy()
            print(f"   {f}: {len(members)} members, mean |Spearman| within family "
                  f"{np.abs(r[np.triu_indices_from(r, 1)]).mean():.2f}, defined "
                  f"{fam_tr[f].notna().mean():.1%}")
        ws = {m: family_weights(fam_tr, tr["log_n_words"].to_numpy(), m)
              for m in ("uniform", "quality", "triad")}
        print("   weights:", {m: {f: round(v, 3) for f, v in w.items()} for m, w in ws.items()})
        hk, _hq, _hc = hard_prefs(tr, axis, "v1", i, j)
        sk, sq, sc = soft_preferences(fam_tr, reliability(tr), duplicate_weight(tr), i, j,
                                      ws["uniform"])
        print(f"   pairs kept: hard V1 {hk.mean():.1%}, soft {sk.mean():.1%}; soft q quantiles "
              f"{qdist(sq[sk])}, c quantiles {qdist(sc[sk])}")
        direct = {"nrc_mean": test[f"nrc_{axis[0].upper()}_mean"].to_numpy(),
                  **{f"fam_{f}": fam_te[f].fillna(0).to_numpy() for f in fam_te},
                  **{f"direct_{m}": direct_score(fam_te, w) for m, w in ws.items()}}
        for name, x in direct.items():
            rep = reaction_report(x, test, (tp["i"], tp["j"]))
            append_result({"id": f"D_{axis[0].upper()}_{name}", "axis": axis, "model": "direct",
                           "sup": "-", "prefs": "-", "inputs": name,
                           "auc_any_bal": round(rep["auc_any_bal"], 4),
                           "nconc_any": round(rep["nconc_any"], 4),
                           "corr": reference_corrs(x, axis, test, refs), "validity": rep,
                           "weights": ws.get(name.replace("direct_", ""), None),
                           "time": datetime.now().isoformat(timespec="seconds")})
            log(f"{axis} direct {name}: auc_bal {rep['auc_any_bal']:.3f}, "
                f"corr {reference_corrs(x, axis, test, refs)}")


def run_one(cid, cfg, tr, va, test, allowed, pairs, tp, refs, args):
    t0 = time.perf_counter()
    axes = ["valence", "arousal"] if cfg["axis"] == "both" else [cfg["axis"]]
    cols = input_columns(allowed, axes[0], cfg["inputs"])
    assert not set(cols) & set(RESERVED), "reserved validation column in inputs"
    fams, prefs, vprefs, ws = {}, [], [], {}
    for ax in axes:
        fams[ax] = (family_scores(tr, ax), family_scores(va, ax, ref=tr))
        ws[ax] = family_weights(fams[ax][0], tr["log_n_words"].to_numpy(), cfg.get("w", "uniform"))
        prefs.append(build_prefs(cfg, ax, tr, fams[ax][0], *pairs["train"], ws[ax]))
        vprefs.append(build_prefs(cfg, ax, va, fams[ax][1], *pairs["val"], ws[ax]))
    keep = np.any([p[0] for p in prefs], axis=0)
    i, j = pairs["train"][0][keep], pairs["train"][1][keep]
    q = np.column_stack([p[1][keep] for p in prefs])
    c = np.column_stack([np.where(p[0], p[2], 0)[keep] for p in prefs]).astype(np.float32)
    scaler = robust_scaler(tr[cols].to_numpy(np.float32))
    groups = target = None
    if cfg.get("lam"):
        codes = {s: k for k, s in enumerate(sorted(tr["source"].unique()))}
        groups = tr["source"].map(codes).to_numpy()
        target = np.column_stack([
            pd.Series(direct_score(fams[ax][0], ws[ax])).groupby(groups).mean().pipe(
                lambda m, ax=ax: (m - direct_score(fams[ax][0], ws[ax]).mean())
                / direct_score(fams[ax][0], ws[ax]).std()).to_numpy() for ax in axes])
    model = RankMLP(len(cols), n_out=len(axes), seed=args.seed)
    hist = model.fit_soft(scaler(tr[cols].to_numpy(np.float32)), i, j, q, c, groups=groups,
                          group_target=target, lam_group=cfg.get("lam", 0.0),
                          epochs=args.epochs, pairs_per_epoch=args.pairs_per_epoch, log=log)
    s_va = model.predict(scaler(va[cols].to_numpy(np.float32)))
    s_te = model.predict(scaler(test[cols].to_numpy(np.float32)))
    vi, vj = pairs["val"]
    used = set(cfg["sup"]) if cfg["sup"] != "v1" else {"L", "C", "R"}
    in_views = set(cfg["inputs"]) if cfg["inputs"] not in ("all", "v1xview") else {"L", "C", "R"}
    res = []
    for a, ax in enumerate(axes):
        vk, vq, vc = vprefs[a]
        dv = s_va[vi, a] - s_va[vj, a]
        clear = vk & (np.abs(2 * vq - 1) > 0.2)
        val_acc = float(np.average((dv[clear] > 0) == (vq[clear] > 0.5), weights=vc[clear]))
        val_loss = float(np.average(np.logaddexp(0, dv[vk]) - vq[vk] * dv[vk], weights=vc[vk]))
        conc = family_concordance(s_va[:, a], fams[ax][1], reliability(va), vi, vj)
        lovo = {f: v for f, v in conc.items() if f not in used and f not in in_views}
        rep = reaction_report(s_te[:, a], test, tp)
        row = {"id": cid, "axis": ax, "model": "rank", "sup": cfg["sup"], "prefs": cfg["prefs"],
               "weights": cfg.get("w", "-") if cfg["prefs"] == "soft" else "-",
               "inputs": cfg["inputs"], "n_inputs": len(cols), "lam_group": cfg.get("lam", 0),
               "pairs_kept": f"{keep.mean():.0%} of {len(keep):,}",
               "q_quantiles": qdist(prefs[a][1][prefs[a][0]]),
               "c_quantiles": qdist(prefs[a][2][prefs[a][0]]),
               "train_loss": [round(h, 4) for h in hist], "val_loss": round(val_loss, 4),
               "val_acc": round(val_acc, 4), "concordance_all": conc, "lovo": lovo or "-",
               "auc_any_bal": round(rep["auc_any_bal"], 4), "nconc_any": round(rep["nconc_any"], 4),
               "validity": rep, "corr": reference_corrs(s_te[:, a], ax, test, refs),
               "raw": score_stats(s_te[:, a], test["source"].to_numpy()),
               "seed": args.seed, "epochs": args.epochs, "pairs_per_epoch": args.pairs_per_epoch,
               "inputs_list": cols, "time_s": round(time.perf_counter() - t0, 1)}
        res.append(row)
    fname = write_submission(cid, axes[0], {ax: s_te[:, a] for a, ax in enumerate(axes)},
                             test[ID].to_numpy())
    np.save(CACHE / f"scores_{cid}.npy", s_te)
    for row in res:
        row["file"] = fname
        append_result(row)
        log(f"{cid} {row['axis']}: val_acc {row['val_acc']}, lovo {row['lovo']}, "
            f"auc_bal {row['auc_any_bal']}, nconc {row['nconc_any']}, corr {row['corr']}")


def cmd_run(args) -> None:
    tr, va, test, allowed = load_frames()
    pairs = {k: (np.load(CACHE / f"pairs_{k}.npz")["i"], np.load(CACHE / f"pairs_{k}.npz")["j"])
             for k in ("train", "val")}
    tp = np.load(CACHE / "test_pairs_k10.npz")
    refs = {k.split("_2026")[0]: pd.read_csv(config.SUBMISSIONS_DIR / k) for k in READ_ONLY_REFS}
    log(f"loaded: train {len(tr):,}, val {len(va):,}, test {len(test):,}")
    for cid in args.ids:
        log(f"== {cid}: {CONFIGS[cid]} ==")
        run_one(cid, CONFIGS[cid], tr, va, test, allowed, pairs,
                (tp["i"], tp["j"]), refs, args)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--k", type=int, default=20)
    sub.add_parser("diag")
    r = sub.add_parser("run")
    r.add_argument("ids", nargs="+", choices=list(CONFIGS))
    r.add_argument("--epochs", type=int, default=3)
    r.add_argument("--pairs-per-epoch", type=int, default=4_000_000)
    r.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()
    {"cache": cmd_cache, "diag": cmd_diag, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
