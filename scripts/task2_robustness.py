# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 phase 4: do the conclusions survive a change of instrument, topic method, sample?

    python scripts/task2_robustness.py
Needs results_<instrument>.json / ced_<instrument>.parquet for the instruments below
(scripts/task2_emotion.py --instrument <name> --no-figures). Writes
reports/task2/phase4_robustness.json and fig/p4_*.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis import config
from hparis.task2 import data, instruments, stats, viz
from hparis.task2 import topics as tp

OUT = config.ROOT / "reports" / "task2"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
AXES = ("valence", "arousal")
INSTR = ["final", "m1_affect", "rank_xview", "textlex", "hmvat_T4"]


def load_res(name):
    p = OUT / f"results_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ss_full(res, ax):
    return {r["source"]: r for r in res[ax]["shift_share"] if r["window"] == "full"}


def instrument_agreement(R):
    out = {}
    ref = R["final"]
    for ax in AXES:
        rz = pd.DataFrame(ref[ax]["topic_profile"]).set_index("topic")[f"{ax}_z"]
        rows = {}
        for n, res in R.items():
            z = pd.DataFrame(res[ax]["topic_profile"]).set_index("topic")[f"{ax}_z"]
            tr = {t["source"]: t["slope_decade"] for t in res[ax]["trend_raw"]}
            cm = {t["source"]: t["slope_decade"] for t in res[ax]["trend_constant_mix"]
                  if t["series"] == "constant_mix"}
            ss = ss_full(res, ax)
            rows[n] = {
                "topic_rank_spearman_vs_final": float(spearmanr(rz, z.reindex(rz.index))[0]),
                "topic_z": z.round(3).to_dict(),
                "trend_raw_sd_decade": {s: round(tr.get(s, np.nan), 3) for s in SOURCES},
                "trend_constant_mix_sd_decade": {s: round(cm.get(s, np.nan), 3) for s in SOURCES},
                "shift_share": {s: {k: round(ss[s][k], 3) for k in ("total", "composition",
                                                                    "within")}
                                for s in ss},
                "shapley_r2": {k: round(v, 4) for k, v in res[ax]["shapley_r2"].items()},
                "r2_full_oof": round(res[ax]["r2_full_oof"], 4),
                "ced_sd_ratio": {r["source"]: round(r["sd_ratio"], 3)
                                 for r in res[ax]["ced_by_source"]},
                "lb_ccc": instruments.REGISTRY[n].lb[AXES.index(ax)],
            }
        out[ax] = rows
    return out


def ced_overlap(names):
    out = {}
    ced = {n: pd.read_parquet(data.CACHE / f"ced_{n}.parquet",
                              columns=["id", "zced_valence", "zced_arousal"]).set_index("id")
           for n in names if (data.CACHE / f"ced_{n}.parquet").exists()}
    for ax in AXES:
        ref = ced["final"][f"zced_{ax}"]
        top_ref = set(ref.index[ref.rank(pct=True) >= 0.99])
        out[ax] = {}
        for n, c in ced.items():
            z = c[f"zced_{ax}"].reindex(ref.index)
            top = set(z.index[z.rank(pct=True) >= 0.99])
            out[ax][n] = {"corr_zced": round(float(np.corrcoef(ref, z)[0, 1]), 3),
                          "top1pct_overlap": round(len(top & top_ref) / len(top_ref), 3)}
    return out


def sample_sensitivity():
    """Shift-share (full window) of the final instrument under alternative choices."""
    df, glove = data.build()
    t = pd.read_parquet(data.CACHE / "topics.parquet")
    df = df.drop(columns=["clean_text"]).merge(t, on="id")
    pred = instruments.load("final")
    df = df.merge(pred, on="id")
    for ax in AXES:
        g = df.groupby("source")[ax]
        df[f"z_{ax}"] = (df[ax] - g.transform("mean")) / g.transform("std")
    # alternative global topic systems
    subst = df["n_words"].to_numpy() >= tp.MIN_WORDS
    rng = np.random.default_rng(7)
    samp = np.concatenate([rng.choice(np.flatnonzero(subst & (df["source"] == s).to_numpy()),
                                      25000, replace=False) for s in SOURCES])
    alt = {}
    for rm, seed in ((0, 0), (2, 0), (1, 11)):
        tr = tp.glove_space(glove, samp, rm)
        km = tp.fit_global(tr(glove[samp]), 10, seed=seed)
        lab = np.full(len(df), 10)
        for s0 in range(0, len(df), 50000):
            sl = slice(s0, s0 + 50000)
            lab[sl] = np.where(subst[sl], km.predict(tr(glove[sl])), 10)
        alt[f"glove_rm{rm}_seed{seed}"] = lab
    dcols = [c for c in df.columns if c.startswith("dic_")]
    hits = df[dcols].to_numpy()
    alt["organisers_themes"] = np.where(hits.sum(1) > 0, hits.argmax(1), 10)
    alt["main"] = df["g_topic"].to_numpy()
    alt["no_topic"] = np.zeros(len(df), int)
    out = {}

    def windows(s, width):
        yrs = np.sort(df.loc[df["source"] == s, "year"].unique())
        yrs = yrs[yrs != 2026]
        return (yrs[0], yrs[0] + width - 1), (yrs[-1] - width + 1, yrs[-1])

    for ax in AXES:
        out[ax] = {}
        y = df[f"z_{ax}"].to_numpy()
        variants = {}
        for name, lab in alt.items():
            variants[f"topics={name}"] = (np.ones(len(df), bool), lab, 4)
        n = df["n_words"].to_numpy()
        variants["drop short+formula"] = (subst & (df["is_formula"] == 0).to_numpy(),
                                          alt["main"], 4)
        variants["drop >300 words"] = (n <= 300, alt["main"], 4)
        variants["window 3y"] = (np.ones(len(df), bool), alt["main"], 3)
        variants["window 6y"] = (np.ones(len(df), bool), alt["main"], 6)
        lo, hi = np.percentile(y, [1, 99])
        for vname, (mask, lab, width) in variants.items():
            yy = y if vname != "winsor" else np.clip(y, lo, hi)
            res = {}
            for s in SOURCES:
                (a0, a1), (b0, b1) = windows(s, width)
                yr = df["year"].to_numpy()
                per = np.where((yr >= a0) & (yr <= a1), 0, np.where((yr >= b0) & (yr <= b1), 1, -1))
                sel = mask & (df["source"] == s).to_numpy() & (per >= 0)
                r = stats.shift_share(lab[sel], yy[sel], per[sel], 0, 1)
                res[s] = {k: round(r[k], 3) for k in ("total", "composition", "within")}
            out[ax][vname] = res
        yw = np.clip(y, lo, hi)
        res = {}
        for s in SOURCES:
            (a0, a1), (b0, b1) = windows(s, 4)
            yr = df["year"].to_numpy()
            per = np.where((yr >= a0) & (yr <= a1), 0, np.where((yr >= b0) & (yr <= b1), 1, -1))
            sel = (df["source"] == s).to_numpy() & (per >= 0)
            r = stats.shift_share(alt["main"][sel], yw[sel], per[sel], 0, 1)
            res[s] = {k: round(r[k], 3) for k in ("total", "composition", "within")}
        out[ax]["winsorised 1%"] = res
    return out


def breaks(res, ax):
    """Best single hinge in each constant-mix yearly series (continuous piecewise-linear fit)."""
    cm = pd.DataFrame(res[ax]["constant_mix"])
    out = {}
    for s in SOURCES:
        c = cm[(cm["source"] == s) & (cm["n"] >= 300)]
        x, y, w = c["t"].to_numpy(float), c["constant_mix"].to_numpy(), c["n"].to_numpy(float)
        def sse(design, y=y, w=w):
            sw = np.sqrt(w)[:, None]
            beta, *_ = np.linalg.lstsq(design * sw, y * sw[:, 0], rcond=None)
            return float(np.sum(w * (y - design @ beta) ** 2)), beta
        lin, b_lin = sse(np.c_[np.ones_like(x), x])
        best = None
        for k in x[3:-3]:
            d = np.c_[np.ones_like(x), x, np.maximum(x - k, 0)]
            e, beta = sse(d)
            if best is None or e < best[1]:
                best = (k, e, beta)
        n = len(x)
        bic_lin = n * np.log(lin / n) + 2 * np.log(n)
        bic_h = n * np.log(best[1] / n) + 4 * np.log(n)    # hinge position counts as a parameter
        out[s] = {"break_year": int(best[0]), "slope_before_decade": round(10 * best[2][1], 3),
                  "slope_after_decade": round(10 * (best[2][1] + best[2][2]), 3),
                  "linear_slope_decade": round(10 * b_lin[1], 3),
                  "delta_bic": round(float(bic_h - bic_lin), 1)}
    return out


def extra_final():
    """Raw-vs-context disagreement and unusual topic x parliament x period cells (final)."""
    ced = pd.read_parquet(data.CACHE / "ced_final.parquet")
    names = json.loads((OUT / "topic_names.json").read_text())["global"]
    out = {}
    for ax in AXES:
        pct = ced.groupby("source")[ax].rank(pct=True)
        zr = ced.groupby("source")[f"zced_{ax}"].rank(pct=True)
        top_raw, top_ced = pct >= 0.95, zr >= 0.95
        sub = ced["g_topic"] != 10
        r = {"jaccard_top5_raw_vs_ced": round(float((top_raw & top_ced).sum()
                                                    / (top_raw | top_ced).sum()), 3),
             "share_top5raw_not_top5ced": round(float((top_raw & ~top_ced).sum()
                                                      / top_raw.sum()), 3),
             "share_top5ced_below_median_raw": round(float((top_ced & (pct < 0.5)).sum()
                                                           / top_ced.sum()), 3),
             "topic_mix_top5raw": (ced.loc[top_raw, "g_topic"].map(lambda k: names[str(k)])
                                   .value_counts(normalize=True).head(4).round(3).to_dict()),
             "topic_mix_top5ced": (ced.loc[top_ced, "g_topic"].map(lambda k: names[str(k)])
                                   .value_counts(normalize=True).head(4).round(3).to_dict())}
        # cells without short interjections (instrument least reliable on < 6 words)
        d = ced[sub].copy()
        d["period"] = (d["year"] // 5) * 5
        sd_src = ced.groupby("source")[ax].std()
        cells = d.groupby(["g_topic", "source", "period"]).agg(
            n=(ax, "size"), m=(f"ced_{ax}", "mean"), s=(f"ced_{ax}", "std")).reset_index()
        cells = cells[cells["n"] >= 300]
        cells["z"] = cells["m"] / (cells["s"] / np.sqrt(cells["n"]))
        from scipy.stats import norm
        p = 2 * norm.sf(np.abs(cells["z"]))
        cells["bonf_p"] = np.minimum(1, p * len(cells))
        cells["effect_sd"] = cells["m"] / sd_src.reindex(cells["source"]).to_numpy()
        top = cells[cells["bonf_p"] < 0.01].sort_values("effect_sd", key=np.abs,
                                                        ascending=False).head(10)
        r["cells_tested"] = len(cells)
        r["cells_significant"] = int((cells["bonf_p"] < 0.01).sum())
        r["unusual_cells"] = [{"topic": names[str(int(t.g_topic))], "source": t.source,
                               "period": f"{int(t.period)}-{int(t.period) + 4}", "n": int(t.n),
                               "effect_sd": round(float(t.effect_sd), 3)}
                              for t in top.itertuples()]
        out[ax] = r
    return out


def fig_agreement(agree, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, a in zip(axes, AXES):
        rows = agree[a]
        names = list(rows)
        x = np.arange(4)
        for j, n in enumerate(names):
            ws = [rows[n]["shift_share"].get(s, {}).get("within", np.nan) for s in SOURCES]
            ax.bar(x + (j - len(names) / 2 + 0.5) * 0.16, ws, width=0.15, color=viz.SERIES[j],
                   label=n, edgecolor=viz.SURFACE, linewidth=1)
        ax.axhline(0, color=viz.INK2, lw=0.8)
        ax.set_xticks(x, [viz.SRC_LABEL[s].replace("House of ", "") for s in SOURCES],
                      fontsize=8)
        ax.set_title(f"{a.capitalize()}: within-topic change, by instrument")
        ax.set_ylabel("SD units (first vs last 4 years)")
    axes[0].legend(fontsize=7, ncol=2)
    fig.savefig(OUT / "fig" / "p4_instrument_within.png")
    plt.close(fig)


def main():
    plt = viz.setup()
    R = {n: r for n in INSTR if (r := load_res(n)) is not None}
    rep = {"instruments": list(R), "agreement": instrument_agreement(R),
           "ced_overlap": ced_overlap(list(R)),
           "breaks": {n: {ax: breaks(r, ax) for ax in AXES} for n, r in R.items()},
           "extra_final": extra_final(), "sensitivity_final": sample_sensitivity()}
    fig_agreement(rep["agreement"], plt)
    (OUT / "phase4_robustness.json").write_text(json.dumps(rep, indent=1, default=float,
                                                           ensure_ascii=False))
    print(json.dumps({k: rep[k] for k in ("ced_overlap", "breaks", "extra_final")}, indent=1))


if __name__ == "__main__":
    main()
