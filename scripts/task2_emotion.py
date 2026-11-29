# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 phases 2-3: emotionality by topic, parliament and time; contextual decomposition.

    python scripts/task2_emotion.py --instrument final            # full run + figures
    python scripts/task2_emotion.py --instrument m1_affect --no-figures

The instrument is any registered prediction file (hparis.task2.instruments): the method is
unchanged when it is swapped. Results: reports/task2/results_<instrument>.json; speech-level
CED in data/processed/task2/ced_<instrument>.parquet (gitignored).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from hparis import config
from hparis.cv import make_folds
from hparis.task2 import data, instruments, stats

OUT = config.ROOT / "reports" / "task2"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
AXES = ("valence", "arousal")
COMMON = (2007, 2019)                    # years covered by all four parliaments
PERIOD_EDGES = [1988, 1993, 1998, 2003, 2008, 2013, 2018, 2023, 2027]


def load_frame(instrument: str, topics: str = "glove") -> tuple[pd.DataFrame, dict]:
    df, _ = data.build()
    tp = pd.read_parquet(data.CACHE / "topics.parquet")
    df = df.drop(columns=["clean_text"]).merge(tp, on="id", how="left")
    pred = instruments.load(instrument)
    df = df.merge(pred, on="id", how="left")
    assert df[list(AXES)].notna().all().all()
    names = json.loads((OUT / "topic_names.json").read_text())
    if topics == "dict":   # organisers' 10 themes: dominant theme by term count, 10 = none
        dcols = [c for c in df.columns if c.startswith("dic_")]
        hits = df[dcols].to_numpy()
        df["g_topic"] = np.where(hits.sum(1) > 0, hits.argmax(1), len(dcols)).astype(int)
        names = {**names, "global": names["dict"]}
    df["period"] = pd.cut(df["year"], PERIOD_EDGES, right=False, labels=False).astype(int)
    for ax in AXES:   # within-parliament standard units: the only cross-parliament currency
        g = df.groupby("source")[ax]
        df[f"z_{ax}"] = (df[ax] - g.transform("mean")) / g.transform("std")
    return df, names


# ------------------------------------------------------------------ design for the model
def design(df: pd.DataFrame) -> tuple[dict, dict]:
    s = df["source"].map({s: i for i, s in enumerate(SOURCES)}).to_numpy()
    k_g = int(df["g_topic"].max()) + 1
    g = df["g_topic"].to_numpy().astype(int)
    k_l = int(df["l_topic"].max()) + 1
    loc = s * k_l + df["l_topic"].to_numpy().astype(int)
    y0 = 1988
    yr = df["year"].to_numpy() - y0
    n_y = 2027 - y0
    per = df["period"].to_numpy()
    n_p = len(PERIOD_EDGES) - 1
    lenbin = np.digitize(np.log1p(df["n_words"].to_numpy()), np.log1p([2, 4, 6, 10, 16, 25, 40,
                                                                         65, 110, 180]))
    fr = (df["lang"] == "fr").to_numpy().astype(int)
    fmt = (fr * 11 + lenbin) * 2 + df["is_formula"].to_numpy().astype(int)
    groups = {
        "global_topic": (g, k_g),
        "local_topic": (loc, 4 * k_l),
        "source": (s, 4),
        "time": (yr, n_y),
        "format": (fmt, 44),
        "topic_x_source": (g * 4 + s, 4 * k_g),
        "source_x_time": (s * n_y + yr, 4 * n_y),
        "topic_x_period": (g * n_p + per, k_g * n_p),
    }
    blocks = {"global topic": ["global_topic"], "local topic": ["local_topic"],
              "parliament": ["source"], "time": ["time"], "format": ["format"]}
    return groups, blocks


def penalties(lam: float) -> dict:
    p = {g: 1.0 for g in ("global_topic", "source", "time", "format")}
    p.update({g: lam for g in ("local_topic", "topic_x_source", "source_x_time",
                               "topic_x_period")})
    return p


MAIN = ["global_topic", "local_topic", "source", "time", "format"]
INTER = ["topic_x_source", "source_x_time", "topic_x_period"]


# ------------------------------------------------------------------ phase 2 pieces
def topic_profile(df: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Per global topic: within-parliament z means (equal weight per parliament), spread, tails."""
    rows = []
    for k, gk in df.groupby("g_topic"):
        r = {"topic": int(k), "name": names["global"].get(str(int(k)), str(k)), "n": len(gk),
             "share": len(gk) / len(df)}
        for ax in AXES:
            z = gk[f"z_{ax}"]
            per_src = gk.groupby("source")[f"z_{ax}"].mean()
            r[f"{ax}_z"] = float(per_src.mean())
            r[f"{ax}_z_min_src"], r[f"{ax}_z_max_src"] = float(per_src.min()), float(per_src.max())
            r[f"{ax}_sd"] = float(z.std())
            r[f"{ax}_hi10"] = float((gk[f"{ax}_pct"] >= 0.9).mean())
            r[f"{ax}_lo10"] = float((gk[f"{ax}_pct"] <= 0.1).mean())
            r[f"{ax}_raw"] = float(gk[ax].mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index("topic")


def slopes_per_decade(df: pd.DataFrame, col: str, by: list[str]) -> pd.DataFrame:
    """OLS slope of yearly means (z units per decade), weighted by n, with a robust SE."""
    out = []
    for key, g in df.groupby(by):
        ym = g.groupby("year")[col].agg(["mean", "count"])
        ym = ym[ym["count"] >= 30]
        if len(ym) < 6:
            continue
        x = ym.index.to_numpy(float)
        w = ym["count"].to_numpy(float)
        xm = np.average(x, weights=w)
        b = np.sum(w * (x - xm) * (ym["mean"] - np.average(ym["mean"], weights=w))) / np.sum(
            w * (x - xm) ** 2)
        res = ym["mean"] - (np.average(ym["mean"], weights=w) + b * (x - xm))
        se = np.sqrt(np.sum(w ** 2 * (x - xm) ** 2 * res ** 2)) / np.sum(w * (x - xm) ** 2)
        out.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                    "slope_decade": 10 * b, "se_decade": 10 * se, "years": len(ym),
                    "n": int(w.sum())})
    return pd.DataFrame(out)


def shift_share_table(df: pd.DataFrame, ax: str, n_boot: int, cells: str = "g_topic") -> list:
    """Per parliament: first vs last 4 covered years, and the common window ends."""
    out = []
    y = df[f"z_{ax}"].to_numpy()
    for s in SOURCES:
        m = (df["source"] == s).to_numpy()
        yrs = np.sort(df.loc[m, "year"].unique())
        yrs = yrs[(yrs != 2026)]          # 2026: half a year
        for label, (a, b) in {"full": ((yrs[0], yrs[0] + 3), (yrs[-1] - 3, yrs[-1])),
                              "common": ((2007, 2010), (2016, 2019))}.items():
            per = np.where((df["year"] >= a[0]) & (df["year"] <= a[1]), 0,
                           np.where((df["year"] >= b[0]) & (df["year"] <= b[1]), 1, -1))
            sel = m & (per >= 0)
            if (per[sel] == 0).sum() < 500 or (per[sel] == 1).sum() < 500:
                continue
            t = df.loc[sel, cells].to_numpy()
            r = stats.shift_share(t, y[sel], per[sel], 0, 1)
            ci = stats.bootstrap_shift_share(t, y[sel], per[sel], 0, 1, n_boot=n_boot)
            top = r["by_topic"].assign(abs_w=lambda d: d["within"].abs()).sort_values(
                "abs_w", ascending=False).head(3)
            out.append({"source": s, "window": label, "p0": f"{a[0]}-{a[1]}",
                        "p1": f"{b[0]}-{b[1]}", "total": r["total"],
                        "composition": r["composition"], "within": r["within"],
                        "ci_total": ci["total"], "ci_composition": ci["composition"],
                        "ci_within": ci["within"],
                        "top_within": {str(int(k)): float(v) for k, v in top["within"].items()},
                        "top_comp": {str(int(k)): float(v) for k, v in r["by_topic"][
                            "composition"].abs().sort_values(ascending=False).head(3).items()}})
    return out


def constant_mix_series(df: pd.DataFrame, ax: str) -> pd.DataFrame:
    """Yearly raw and constant-mix means per parliament (z units, parliament's pooled mix)."""
    out = []
    for s in SOURCES:
        g = df[(df["source"] == s) & (df["year"] < 2026)]
        cc = stats.constant_composition(g["g_topic"].to_numpy(), g[f"z_{ax}"].to_numpy(),
                                        g["year"].to_numpy())
        out.append(cc.assign(source=s))
    return pd.concat(out).reset_index()


# ------------------------------------------------------------------ main
def run(instrument: str, figures: bool, n_boot: int, lam: float | None,
        topics: str = "glove") -> dict:
    t0 = time.perf_counter()
    df, names = load_frame(instrument, topics)
    tag = instrument if topics == "glove" else f"{instrument}_{topics}"
    for ax in AXES:
        df[f"{ax}_pct"] = df.groupby("source")[ax].rank(pct=True)
    res = {"instrument": instrument, "n": len(df)}
    groups, blocks = design(df)
    folds = make_folds(df["text_norm"].reset_index(drop=True), n_splits=5, seed=config.SEED)

    for ax in AXES:
        R = {}
        y = df[ax].to_numpy(np.float64)
        # 2.2 topic sensitivity
        prof = topic_profile(df, names)
        R["topic_profile"] = prof.reset_index().to_dict("records")
        loc = df.groupby(["source", "l_topic"]).agg(
            n=(ax, "size"), z=(f"z_{ax}", "mean"), sd=(f"z_{ax}", "std"),
            hi10=(f"{ax}_pct", lambda p: (p >= 0.9).mean())).reset_index()
        R["local_profile"] = loc.to_dict("records")
        # 2.3 time: trends per parliament (raw z and constant mix)
        cm = constant_mix_series(df, ax)
        R["constant_mix"] = cm.to_dict("records")
        tr_raw = slopes_per_decade(df[df["year"] < 2026], f"z_{ax}", ["source"])
        R["trend_raw"] = tr_raw.to_dict("records")
        cm_long = cm.rename(columns={"t": "year"})
        tr_cm = []
        for s in SOURCES:
            c = cm_long[cm_long["source"] == s]
            x, w = c["year"].to_numpy(float), c["n"].to_numpy(float)
            for col in ("raw", "constant_mix"):
                b = np.polyfit(x, c[col].to_numpy(), 1, w=np.sqrt(w))[0]
                tr_cm.append({"source": s, "series": col, "slope_decade": 10 * b})
        R["trend_constant_mix"] = tr_cm
        R["trend_topic_source"] = slopes_per_decade(
            df[(df["year"] < 2026) & (df["g_topic"] >= 0)], f"z_{ax}",
            ["source", "g_topic"]).to_dict("records")
        # 2.6 shift-share
        R["shift_share"] = shift_share_table(df, ax, n_boot)
        df["topic_len"] = df["g_topic"] * 3 + pd.cut(df["n_words"], [-1, 15, 60, 10 ** 6],
                                                     labels=False).astype(int)
        R["shift_share_topic_x_length"] = shift_share_table(df, ax, 0, cells="topic_len")
        # 2.4 trajectories: correlation of constant-mix series in the common window
        piv = cm[(cm["t"] >= COMMON[0]) & (cm["t"] <= COMMON[1])].pivot(
            index="t", columns="source", values="constant_mix")
        R["trajectory_corr"] = piv.corr().round(3).to_dict()
        # topic x source profile (z means) and its cross-parliament agreement
        ts = df.groupby(["g_topic", "source"])[f"z_{ax}"].agg(["mean", "count"]).reset_index()
        R["topic_x_source"] = ts.to_dict("records")
        tsp = ts.pivot(index="g_topic", columns="source", values="mean")
        R["topic_profile_corr"] = tsp.corr(method="spearman").round(3).to_dict()

        # 2.7 explained variance (pooled out-of-fold, text-grouped folds): penalty, Shapley
        if lam is None:
            sc = {c: stats.r2(y, stats.oof_predict(groups, y, folds, penalties(c), MAIN + INTER))
                  for c in (10.0, 100.0, 1000.0)}
            lam_ax = max(sc, key=sc.get)
            R["lambda_scores"] = sc
        else:
            lam_ax = lam
        R["lambda"] = lam_ax
        pen = penalties(lam_ax)
        phi, val = stats.shapley_r2(groups, y, blocks, pen, folds)
        R["shapley_r2"], R["subset_r2"] = phi, val
        full_main = val[tuple(blocks)] if tuple(blocks) in val else val["+".join(blocks)]
        R["r2_main_oof"] = full_main
        m_in = stats.AdditiveContext(pen).fit(groups, y, MAIN + INTER)
        R["r2_full_insample"] = stats.r2(y, m_in.predict(groups))
        for inter in INTER:
            R[f"r2_plus_{inter}"] = stats.r2(y, stats.oof_predict(groups, y, folds, pen,
                                                                  MAIN + [inter]))
        # one vote per distinct text: formulas repeated thousands of times weigh as one
        if figures:   # main run only (costly)
            w_dedup = 1.0 / df.groupby("text_norm")["id"].transform("size").to_numpy()
            phi_d, val_d = stats.shapley_r2(groups, y, blocks, pen, folds, w=w_dedup)
            R["shapley_r2_dedup"], R["r2_main_oof_dedup"] = phi_d, val_d["+".join(blocks)]

        # 3. cross-fitted contextual expectation -> CED and components
        expected, comps, base = stats.cross_fit(groups, y, folds, pen, MAIN + INTER)
        ced = y - expected
        R["r2_full_oof"] = stats.r2(y, expected)
        df[f"exp_{ax}"] = expected
        df[f"ced_{ax}"] = ced
        df[f"base_{ax}"] = base
        for c in comps.columns:
            df[f"c_{ax}_{c}"] = comps[c].to_numpy()
        # standardised CED: residual spread by parliament x format x global topic cell
        cell = df["source"] + "|" + df["g_topic"].astype(str) + "|" + pd.cut(
            df["n_words"], [-1, 15, 60, 10 ** 6], labels=False).astype(str)
        sd = pd.Series(ced).groupby(cell.to_numpy()).transform("std").to_numpy()
        df[f"zced_{ax}"] = ced / np.maximum(sd, 1e-6)
        # 3.4 exploitation (out-of-sample residuals)
        ext = (np.abs(df[f"zced_{ax}"]) > 2.5)
        R["ced_by_topic"] = df.groupby("g_topic").agg(
            sd=(f"ced_{ax}", "std"), mean=(f"ced_{ax}", "mean"),
            p_ext=(f"zced_{ax}", lambda z: (np.abs(z) > 2.5).mean()), n=(ax, "size")
        ).reset_index().to_dict("records")
        R["ced_by_source"] = df.groupby("source").agg(
            sd=(f"ced_{ax}", "std"), mean=(f"ced_{ax}", "mean"),
            p_ext=(f"zced_{ax}", lambda z: (np.abs(z) > 2.5).mean()),
            sd_ratio=(f"ced_{ax}", lambda c: c.std())).reset_index().to_dict("records")
        tot_sd = df.groupby("source")[ax].std()
        for r in R["ced_by_source"]:
            r["sd_ratio"] = r["sd"] / tot_sd[r["source"]]
        R["ced_sd_by_source_year"] = df[df["year"] < 2026].groupby(["source", "year"]).agg(
            sd=(f"ced_{ax}", "std"), p_ext=(f"zced_{ax}", lambda z: (np.abs(z) > 2.5).mean()),
            mean=(f"ced_{ax}", "mean"), n=(ax, "size")).reset_index().to_dict("records")
        R["ced_sd_trend"] = slopes_per_decade(
            df[df["year"] < 2026].assign(abs_ced=np.abs(df[f"ced_{ax}"])), "abs_ced",
            ["source"]).to_dict("records")
        R["share_extreme"] = float(ext.mean())
        # raw-vs-context disagreement
        hi_raw = df[f"{ax}_pct"] >= 0.95
        R["top5_raw_low_ced"] = float((hi_raw & (df[f"zced_{ax}"] < 0.5)).sum() / hi_raw.sum())
        top_ced = df[f"zced_{ax}"].rank(pct=True) >= 0.95
        R["top5_ced_mid_raw"] = float((top_ced & df[f"{ax}_pct"].between(0.25, 0.75)).sum()
                                      / top_ced.sum())
        # topic x parliament x period cells unusually emotional (mean CED of a model WITHOUT
        # the 3-way term; the cell itself is out-of-fold for every speech)
        cells = df.groupby(["g_topic", "source", "period"]).agg(
            n=(ax, "size"), mean_ced=(f"ced_{ax}", "mean"), sd=(f"ced_{ax}", "std")).reset_index()
        cells = cells[cells["n"] >= 150].copy()
        cells["z"] = cells["mean_ced"] / (cells["sd"] / np.sqrt(cells["n"]))
        from scipy.stats import norm
        p = 2 * norm.sf(np.abs(cells["z"]))
        order = np.argsort(p)
        q = np.empty_like(p)
        q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        cells["q"] = q
        cells["effect_sd"] = cells["mean_ced"] / df.groupby("source")[ax].std().reindex(
            cells["source"]).to_numpy()
        R["unusual_cells"] = cells[cells["q"] < 0.01].sort_values(
            "effect_sd", key=np.abs, ascending=False).head(25).to_dict("records")
        R["n_cells_tested"] = len(cells)
        res[ax] = R
        print(f"{instrument} {ax} done ({time.perf_counter() - t0:.0f}s): "
              f"R2 main {full_main:.3f} "
              f"oof {R['r2_full_oof']:.3f} shapley {phi}", flush=True)

    keep = ["id", "source", "year", "g_topic", "l_topic", "n_words", "valence", "arousal"] + [
        c for c in df.columns if c.startswith(("exp_", "ced_", "zced_", "base_", "c_"))]
    df[keep].to_parquet(data.CACHE / f"ced_{tag}.parquet")
    (OUT / f"results_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", default="final")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--topics", choices=["glove", "dict"], default="glove")
    a = ap.parse_args()
    run(a.instrument, not a.no_figures, a.n_boot, a.lam, a.topics)


if __name__ == "__main__":
    main()
