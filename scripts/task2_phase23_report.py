# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 phases 2-3 figures from results_<instrument>.json and ced_<instrument>.parquet.

    python scripts/task2_phase23_report.py --instrument final
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from hparis import config
from hparis.task2 import data, viz
from hparis.task2.topics import clean_excerpt

OUT = config.ROOT / "reports" / "task2"
FIG = OUT / "fig"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
AXES = ("valence", "arousal")
COMP_LABEL = {"global_topic": "global topic", "local_topic": "local topic",
              "source": "parliament", "time": "year", "format": "format (length)",
              "topic_x_source": "topic × parliament", "source_x_time": "parliament × year",
              "topic_x_period": "topic × period"}


def fig_topic_map(res, names, plt):
    gname = names["global"]
    prof = pd.DataFrame(res["arousal"]["topic_profile"]).set_index("topic")
    profv = pd.DataFrame(res["valence"]["topic_profile"]).set_index("topic")
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.axhline(0, color=viz.INK2, lw=0.8)
    ax.axvline(0, color=viz.INK2, lw=0.8)
    for k in prof.index:
        x, y = profv.loc[k, "valence_z"], prof.loc[k, "arousal_z"]
        ax.errorbar(x, y, xerr=[[x - profv.loc[k, "valence_z_min_src"]],
                                [profv.loc[k, "valence_z_max_src"] - x]],
                    yerr=[[y - prof.loc[k, "arousal_z_min_src"]],
                          [prof.loc[k, "arousal_z_max_src"] - y]],
                    fmt="o", ms=4 + 60 * prof.loc[k, "share"], color=viz.SERIES[0],
                    ecolor="#9ec5f4", elinewidth=1, mec="white", mew=1.5)
        ax.annotate(gname[str(k)], (x, y), xytext=(5, 4), textcoords="offset points",
                    fontsize=7.5, color=viz.INK)
    ax.set_xlabel("valence (mean within-parliament z; bars = range over the 4 parliaments)")
    ax.set_ylabel("arousal (mean within-parliament z)")
    ax.set_title("Emotional profile of the global topics")
    fig.savefig(FIG / "p2_topic_map.png")
    plt.close(fig)


def fig_constant_mix(res, plt, ax_name):
    cm = pd.DataFrame(res[ax_name]["constant_mix"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, s in zip(axes, SOURCES):
        c = cm[(cm["source"] == s) & (cm["n"] >= 300)]
        ax.plot(c["t"], c["raw"], color=viz.INK2, lw=1.5, label="raw mean")
        ax.plot(c["t"], c["constant_mix"], color=viz.SRC_COLOR[s], lw=2,
                label="constant topic mix")
        ax.axhline(0, color=viz.GRID, lw=1)
        ax.set_title(viz.SRC_LABEL[s], fontsize=9)
    axes[0].set_ylabel(f"{ax_name} (within-parliament z)")
    axes[0].legend(loc="best", fontsize=7.5)
    fig.suptitle(f"{ax_name.capitalize()} over time: raw vs constant topic mix", x=0.01,
                 ha="left", fontweight="bold")
    fig.savefig(FIG / f"p2_constant_mix_{ax_name}.png")
    plt.close(fig)


def fig_shift_share(res, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, a in zip(axes, AXES):
        ss = [r for r in res[a]["shift_share"] if r["window"] == "full"]
        labels = [f"{viz.SRC_LABEL[r['source']]}\n{r['p0']} → {r['p1']}" for r in ss]
        y = np.arange(len(ss))
        for j, (key, col, lab) in enumerate((("total", viz.INK2, "total change"),
                                             ("composition", viz.SERIES[1], "agenda composition"),
                                             ("within", viz.SERIES[0], "within-topic"))):
            vals = [r[key] for r in ss]
            ci = np.array([r[f"ci_{key}"] for r in ss])
            ax.barh(y + (j - 1) * 0.26, vals, height=0.24, color=col, label=lab)
            ax.errorbar(vals, y + (j - 1) * 0.26, xerr=[np.array(vals) - ci[:, 0],
                                                         ci[:, 1] - np.array(vals)],
                        fmt="none", ecolor=viz.INK, elinewidth=0.8, capsize=2)
        ax.axvline(0, color=viz.INK2, lw=0.8)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlabel("change in mean (within-parliament SD units)")
        ax.set_title(a.capitalize())
    axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(1.0, -0.2), ncol=3)
    fig.suptitle("Where does the change come from? Symmetric shift-share, first vs last 4 years",
                 x=0.01, y=1.03, ha="left", fontweight="bold")
    fig.savefig(FIG / "p2_shift_share.png")
    plt.close(fig)


def fig_shapley(res, plt):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    players = list(res["valence"]["shapley_r2"])
    left = np.zeros(2)
    for j, p in enumerate(players):
        vals = np.array([res[a]["shapley_r2"][p] for a in AXES]) * 100
        ax.barh([0, 1], vals, left=left, color=viz.SERIES[j], label=p, height=0.55,
                edgecolor=viz.SURFACE, linewidth=2)
        left += vals
    inter = np.array([(res[a]["r2_full_oof"] - res[a]["r2_main_oof"]) * 100
                      for a in AXES])
    ax.barh([0, 1], inter, left=left, color="#c3c2b7", label="interactions", height=0.55,
            edgecolor=viz.SURFACE, linewidth=2)
    for i, a in enumerate(AXES):
        ax.text(left[i] + inter[i] + 0.4, i, f"{left[i] + inter[i]:.1f} %", va="center",
                fontsize=8)
    ax.set_yticks([0, 1], ["valence", "arousal"])
    ax.set_xlabel("out-of-fold R² (%), group Shapley attribution")
    ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    ax.set_title("How much of the predicted emotionality does context explain?")
    fig.savefig(FIG / "p2_shapley_r2.png")
    plt.close(fig)


def fig_topic_source(res, names, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, a in zip(axes, AXES):
        ts = pd.DataFrame(res[a]["topic_x_source"])
        piv = ts.pivot(index="g_topic", columns="source", values="mean")[SOURCES]
        im = ax.imshow(piv.to_numpy(), cmap=viz.DIV, vmin=-0.8, vmax=0.8, aspect="auto")
        ax.set_xticks(range(4), [viz.SRC_LABEL[s].split()[0] if s != "uk_commons" else "UK"
                                 for s in SOURCES])
        ax.set_title(a.capitalize())
        ax.grid(False)
    axes[0].set_yticks(range(piv.shape[0]), [names["global"][str(k)] for k in piv.index],
                       fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="mean within-parliament z")
    fig.suptitle("Topic × parliament: same topic, same direction?", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(FIG / "p2_topic_x_source.png")
    plt.close(fig)


def fig_ced_dispersion(res, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=False)
    for ax, a in zip(axes, AXES):
        d = pd.DataFrame(res[a]["ced_sd_by_source_year"])
        for s in SOURCES:
            c = d[(d["source"] == s) & (d["n"] >= 300)]
            ax.plot(c["year"], c["p_ext"] * 100, color=viz.SRC_COLOR[s], label=viz.SRC_LABEL[s])
        ax.set_title(f"{a.capitalize()}: contextually extreme speeches (|CED_z| > 2.5)")
        ax.set_ylabel("%")
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / "p3_ced_extremes_time.png")
    plt.close(fig)


def waterfall(ax, row, a, names, plt):
    comps = [c for c in COMP_LABEL if f"c_{a}_{c}" in row.index]
    vals = [row[f"c_{a}_{c}"] for c in comps]
    labels = ["baseline"] + [COMP_LABEL[c] for c in comps] + ["CED (residual)", "score"]
    start = row[f"base_{a}"]
    x = 0
    ax.bar(x, start, color="#c3c2b7", width=0.6)
    level = start
    for v in vals + [row[f"ced_{a}"]]:
        x += 1
        col = viz.SERIES[0] if v < 0 else viz.SERIES[7]
        if x == len(vals) + 1:
            col = viz.SERIES[6]
        ax.bar(x, v, bottom=level, color=col, width=0.6)
        level += v
    ax.bar(x + 1, row[a], color=viz.INK2, width=0.6)
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
    lo = min(start, row[a], row[f"exp_{a}"]) - 0.08
    hi = max(start, row[a], row[f"exp_{a}"]) + 0.08
    ax.set_ylim(lo, hi)
    ax.axhline(row[f"exp_{a}"], color=viz.SERIES[6], lw=1, ls="--")


def examples(instrument, names, plt):
    ced = pd.read_parquet(data.CACHE / f"ced_{instrument}.parquet")
    base, _ = data.build()
    ced = ced.merge(base[["id", "clean_text", "is_formula"]], on="id")
    a = "arousal"
    pct = ced.groupby("source")[a].rank(pct=True)
    zc = ced[f"zced_{a}"]
    ok = (ced["n_words"].between(25, 110)) & (ced["is_formula"] == 0)
    rng = np.random.default_rng(3)
    picks = {
        "high raw, ordinary in context": (ced["n_words"].between(8, 110) & (ced["is_formula"] == 0)
                                           & (pct >= 0.9) & (zc < 0.2)),
        "moderate raw, unusual in context": ok & pct.between(0.45, 0.7) & (zc > 2.2),
        "high raw, unusual in context": ok & (pct >= 0.97) & (zc > 2.5),
        "low raw, unusually calm in context": ok & pct.between(0.3, 0.55) & (zc < -2.2),
    }
    rows = []
    for lab, m in picks.items():
        cand = np.flatnonzero(m.to_numpy())
        if len(cand):
            i = rng.choice(cand)
            rows.append((lab, ced.iloc[i]))
    fig, axes = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 3.6), sharey=False)
    md = [f"# Phase 3 — speech-level examples (arousal, instrument `{instrument}`)\n",
          ("Excerpts are short, with personal names masked; they illustrate the method only and "
          "carry no judgement on any speaker.\n")]
    for ax, (lab, r) in zip(np.atleast_1d(axes), rows):
        waterfall(ax, r, a, names, plt)
        ax.set_title(f"{lab}\n{viz.SRC_LABEL[r['source']]} {int(r['year'])}", fontsize=8)
        gl = names["global"][str(int(r["g_topic"]))]
        ll = names["local"][r["source"]].get(str(int(r["l_topic"])), "short/none")
        md.append(f"## {lab}\n\n- {viz.SRC_LABEL[r['source']]}, {int(r['year'])}; global topic "
                  f"**{gl}**, local topic **{ll}**, {int(r['n_words'])} words\n"
                  f"- arousal {r[a]:.3f} (percentile in parliament {pct[r.name]:.2f}), expected "
                  f"{r[f'exp_{a}']:.3f}, **CED {r[f'ced_{a}']:+.3f}** (standardised "
                  f"{r[f'zced_{a}']:+.2f}); valence {r['valence']:.3f}, CED "
                  f"{r['ced_valence']:+.3f}\n- contributions: " + ", ".join(
                      f"{COMP_LABEL[c]} {r[f'c_{a}_{c}']:+.3f}" for c in COMP_LABEL
                      if f"c_{a}_{c}" in r.index) +
                  f"\n- excerpt: « {clean_excerpt(r['clean_text'], 260)} »\n")
    fig.suptitle("Arousal decomposed: baseline + context terms + residual (CED) = score",
                 x=0.01, y=1.08, ha="left", fontweight="bold")
    fig.savefig(FIG / "p3_waterfalls.png")
    plt.close(fig)
    (OUT / "phase3_examples.md").write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", default="final")
    a = ap.parse_args()
    plt = viz.setup()
    res = json.loads((OUT / f"results_{a.instrument}.json").read_text())
    names = json.loads((OUT / "topic_names.json").read_text())
    fig_topic_map(res, names, plt)
    for ax_name in AXES:
        fig_constant_mix(res, plt, ax_name)
    fig_shift_share(res, plt)
    fig_shapley(res, plt)
    fig_topic_source(res, names, plt)
    fig_ced_dispersion(res, plt)
    examples(a.instrument, names, plt)


if __name__ == "__main__":
    main()
