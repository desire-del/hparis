# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 phase 1 figures and tables (aggregates only, no speech text except masked excerpts).

    python scripts/task2_phase1_report.py
Needs data/processed/task2/topics.parquet and reports/task2/topic_names.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hparis import config
from hparis.task2 import data, viz

OUT = config.ROOT / "reports" / "task2"
FIG = OUT / "fig"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = (p + q) / 2
    def kl(a, b):
        a, b = a + 1e-12, b + 1e-12
        return float(np.sum(a * np.log2(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    plt = viz.setup()
    df, _ = data.build()
    tp = pd.read_parquet(data.CACHE / "topics.parquet")
    df = df.drop(columns=["clean_text"]).merge(tp, on="id")
    names = json.loads((OUT / "topic_names.json").read_text())
    gname = {int(k): v for k, v in names["global"].items()}
    K = len(gname)
    rep = {}

    # 1. prevalence by parliament (share of speeches, %)
    prev = pd.crosstab(df["g_topic"], df["source"], normalize="columns") * 100
    prev = prev[SOURCES]
    pooled = df["g_topic"].value_counts(normalize=True).sort_index() * 100   # 25 % per source
    order = pooled.drop(K - 1, errors="ignore").sort_values(ascending=False).index.tolist()
    order += [K - 1]
    rep["prevalence"] = {gname[k]: {"pooled": round(float(pooled[k]), 2),
                                    **{s: round(float(prev.loc[k, s]), 2) for s in SOURCES}}
                         for k in order}
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    mat = prev.loc[order].to_numpy()
    im = ax.imshow(mat, cmap=viz.SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(4), [viz.SRC_LABEL[s].replace(" House of ", "\n") for s in SOURCES])
    ax.set_yticks(range(len(order)), [gname[k] for k in order])
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if mat[i, j] > mat.max() * 0.55 else viz.INK)
    ax.grid(False)
    ax.set_title("Share of speeches by global topic and parliament (%)")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.savefig(FIG / "p1_topic_prevalence.png")
    plt.close(fig)

    # 2. agenda convergence: Jensen-Shannon divergence between parliaments' topic mixes
    sub = df[(df["g_topic"] != K - 1) & (df["year"] < 2026)]
    rows = []
    for y, gy in sub.groupby("year"):
        mix = {s: gy[gy["source"] == s]["g_topic"].value_counts(normalize=True).reindex(
            range(K - 1), fill_value=0).to_numpy() for s in SOURCES if (gy["source"] == s).sum() > 300}
        for a in range(4):
            for b in range(a + 1, 4):
                sa, sb = SOURCES[a], SOURCES[b]
                if sa in mix and sb in mix:
                    rows.append({"year": y, "pair": f"{sa}-{sb}", "jsd": jsd(mix[sa], mix[sb])})
    conv = pd.DataFrame(rows)
    rep["agenda_jsd_mean_by_pair"] = conv.groupby("pair")["jsd"].mean().round(4).to_dict()
    common = conv[(conv["year"] >= 2007) & (conv["year"] <= 2019)]
    trend = {}
    for p, g in common.groupby("pair"):
        trend[p] = round(float(np.polyfit(g["year"], g["jsd"], 1)[0] * 10), 4)
    rep["agenda_jsd_slope_decade_2007_2019"] = trend
    # within-parliament agenda drift: JSD between first and last 4 years
    drift = {}
    for s in SOURCES:
        g = sub[sub["source"] == s]
        yrs = np.sort(g["year"].unique())
        a = g[g["year"] <= yrs[0] + 3]["g_topic"].value_counts(normalize=True).reindex(
            range(K - 1), fill_value=0).to_numpy()
        b = g[g["year"] >= yrs[-1] - 3]["g_topic"].value_counts(normalize=True).reindex(
            range(K - 1), fill_value=0).to_numpy()
        drift[s] = round(jsd(a, b), 4)
    rep["agenda_drift_first_last_4y"] = drift

    # 3. temporal evolution of each topic, per parliament (share by 4-year bin)
    sub2 = df[df["year"] < 2026].copy()
    sub2["bin"] = (sub2["year"] // 4) * 4
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    shares = {}
    for ax, s in zip(axes, SOURCES):
        g = sub2[sub2["source"] == s]
        tab = pd.crosstab(g["g_topic"], g["bin"], normalize="columns").reindex(order).fillna(0)
        shares[s] = tab
        im = ax.imshow(tab.to_numpy() * 100, cmap=viz.SEQ, aspect="auto", vmin=0, vmax=30)
        ax.set_xticks(range(tab.shape[1]), [f"{b}" for b in tab.columns], rotation=90)
        ax.set_title(viz.SRC_LABEL[s], fontsize=9)
        ax.grid(False)
    axes[0].set_yticks(range(len(order)), [gname[k] for k in order])
    fig.colorbar(im, ax=axes, shrink=0.6, label="% of speeches (4-year bins)")
    fig.suptitle("Agenda over time: topic shares by parliament", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(FIG / "p1_topic_time.png")
    plt.close(fig)
    # largest share changes (first vs last bin) per parliament
    rep["largest_share_changes"] = {}
    for s, tab in shares.items():
        d = (tab.iloc[:, -1] - tab.iloc[:, 0]) * 100
        d = d.drop(K - 1, errors="ignore")
        rep["largest_share_changes"][s] = {gname[k]: round(float(v), 1) for k, v in
                                           d.reindex(d.abs().sort_values(ascending=False)
                                                     .index[:4]).items()}

    # 4. global <-> local correspondence (row = local topic, share of its speeches per global)
    lname = names["local"]
    blocks = []
    ylab = []
    for s in SOURCES:
        g = df[(df["source"] == s)]
        tab = pd.crosstab(g["l_topic"], g["g_topic"], normalize="index").reindex(
            columns=order, fill_value=0)
        tab = tab.loc[[i for i in tab.index if str(int(i)) in lname[s]]]
        blocks.append(tab)
        ylab += [f"{viz.SRC_LABEL[s][:6]} · {lname[s][str(int(i))]}" for i in tab.index]
    corr = pd.concat(blocks)
    rep["local_to_global"] = {lab: {gname[int(c)]: round(float(v), 2) for c, v in
                                    row.sort_values(ascending=False).head(2).items()}
                              for lab, (_, row) in zip(ylab, corr.iterrows())}
    fig, ax = plt.subplots(figsize=(7.5, 0.18 * len(ylab) + 1.5))
    ax.imshow(corr.to_numpy(), cmap=viz.SEQ, aspect="auto", vmin=0, vmax=0.8)
    ax.set_yticks(range(len(ylab)), ylab, fontsize=6.5)
    ax.set_xticks(range(len(order)), [gname[k] for k in order], rotation=60, ha="right",
                  fontsize=7)
    ax.grid(False)
    for b in np.cumsum([len(x) for x in blocks])[:-1]:
        ax.axhline(b - 0.5, color="white", lw=2)
    ax.set_title("Local topics (rows) -> global topics: share of the local topic's speeches")
    fig.savefig(FIG / "p1_local_global.png")
    plt.close(fig)

    # 5. organisers' themes: coverage and mapping to global topics (lift)
    dcols = [c for c in df.columns if c.startswith("dic_")]
    has = (df[dcols] > 0)
    rep["dictionary_coverage_any"] = {s: round(float(has[df["source"] == s].any(axis=1).mean()), 3)
                                      for s in SOURCES}
    rep["dictionary_theme_rate"] = {c[4:]: {s: round(float(has.loc[df["source"] == s, c].mean()), 3)
                                            for s in SOURCES} for c in dcols}
    lift = pd.DataFrame({c[4:]: has[c].groupby(df["g_topic"]).mean() / has[c].mean()
                         for c in dcols}).reindex(order)
    rep["dictionary_best_global"] = {c: gname[int(lift[c].idxmax())] for c in lift.columns}
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.imshow(np.log2(lift.to_numpy() + 1e-3), cmap=viz.DIV, vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(lift.columns)), lift.columns, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(order)), [gname[k] for k in order], fontsize=8)
    ax.grid(False)
    ax.set_title("Organisers' themes vs discovered topics (log2 lift of term presence)")
    fig.savefig(FIG / "p1_dictionary_lift.png")
    plt.close(fig)

    (OUT / "phase1_results.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
