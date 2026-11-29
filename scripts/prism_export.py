# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""PRISM web observatory: export existing Task 2 results to one small file for site/.

    python scripts/prism_export.py                     # -> site/data/prism-data.js
    python scripts/prism_export.py --bundle            # + site/prism.html (single file)
    python scripts/prism_export.py --no-text           # no speech excerpts at all

Nothing is trained or predicted here. Inputs (all produced by the Task 2 pipeline):
  reports/task2/topic_names.json, phase1_topic_words.json, phase1_results.json,
  results_<instrument>.json and, when present, phase1_method_comparison.json,
  phase4_robustness.json, results_<other instrument>.json;
  data/processed/task2/base.parquet, ced_<instrument>.parquet (gitignored).
Output: aggregates (counts, means, sums of squares) and a documented sample of short speech
excerpts with personal names masked. No speaker identity exists in the data.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hparis import config
from hparis.task2 import instruments, stats

REP = config.ROOT / "reports" / "task2"
CACHE = config.DATA_PROCESSED / "task2"
SITE = config.ROOT / "site"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
SRC_LABEL = {"assemblee": "Assemblée nationale", "senat": "Sénat (France)",
             "uk_commons": "UK House of Commons", "us_congress": "US Congress"}
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
AXES = ("valence", "arousal")
PERIOD_EDGES = [1988, 1993, 1998, 2003, 2008, 2013, 2018, 2023, 2027]   # as task2_emotion
COMP = ["global_topic", "local_topic", "source", "time", "format", "topic_x_source",
        "source_x_time", "topic_x_period"]
MIN_PERIOD_N = 500        # same support rule as the pipeline's shift-share table


def rnd(x, d: int = 4):
    """Round floats recursively; NaN/inf -> None (valid JSON)."""
    if isinstance(x, dict):
        return {str(k): rnd(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, d) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), d)
    return x


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def period_label(i: int) -> str:
    return f"{PERIOD_EDGES[i]}–{min(PERIOD_EDGES[i + 1] - 1, 2026)}"


# ------------------------------------------------------------------ frame
def load_frame(inst: str) -> pd.DataFrame:
    ced = pd.read_parquet(CACHE / f"ced_{inst}.parquet")
    base = pd.read_parquet(CACHE / "base.parquet",
                           columns=["id", "lang", "is_formula", "n_copies_norm"])
    df = ced.merge(base, on="id", how="left")
    df["period"] = pd.cut(df["year"], PERIOD_EDGES, right=False, labels=False).astype(int)
    df["s"] = df["source"].map({s: i for i, s in enumerate(SOURCES)}).astype(int)
    for ax in AXES:   # within-parliament standard units, exactly as the pipeline
        g = df.groupby("source")[ax]
        df[f"z_{ax}"] = (df[ax] - g.transform("mean")) / g.transform("std")
        df[f"pct_{ax}"] = g.rank(pct=True)
    return df


# ------------------------------------------------------------------ meta
def meta(df: pd.DataFrame, inst: str, res: dict) -> dict:
    corpus = {}
    for key, f in (("train", config.TRAIN_FILE), ("test", config.TEST_FILE),
                   ("italia", config.ITALIA_FILE)):
        p = config.DATA_PROCESSED / f"{f}.parquet"
        if p.exists():
            corpus[key] = pq.read_metadata(p).num_rows
    by_src = {s: {"n": int((df["source"] == s).sum()),
                  "y0": int(df.loc[df["source"] == s, "year"].min()),
                  "y1": int(df.loc[df["source"] == s, "year"].max()),
                  "label": SRC_LABEL[s], "lang": LANG[s]} for s in SOURCES}
    reg = instruments.REGISTRY.get(inst)
    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "instrument": {"name": inst, "family": reg.family if reg else inst,
                       "lb_ccc": list(reg.lb) if reg else [None, None]},
        "corpus": corpus,
        "analyzed": {"n": len(df), "y0": int(df["year"].min()), "y1": int(df["year"].max()),
                     "by_source": by_src},
        "sources": SOURCES,
        "periods": [period_label(i) for i in range(len(PERIOD_EDGES) - 1)],
        "period_edges": PERIOD_EDGES,
        "lambda": {ax: res[ax].get("lambda") for ax in AXES},
    }


# ------------------------------------------------------------------ topics
def topics_block(df: pd.DataFrame, names: dict, words: dict, p1: dict | None) -> dict:
    k_g = len(names["global"])
    cnt = pd.crosstab(df["g_topic"], df["source"]).reindex(index=range(k_g), columns=SOURCES,
                                                           fill_value=0)
    glob = []
    for k in range(k_g):
        w = words.get("global", {}).get(str(k), {})
        glob.append({
            "id": k, "name": names["global"][str(k)],
            "desc": names.get("global_description", {}).get(str(k), ""),
            "kw_fr": w.get("fr", [])[:10], "kw_en": w.get("en", [])[:10],
            "n": int(cnt.loc[k].sum()), "n_src": [int(v) for v in cnt.loc[k]],
            "examples": words.get("global_examples", {}).get(str(k), {}),
        })
    local = {}
    for s in SOURCES:
        d = df[df["source"] == s]
        k_l = len(names["local"][s])
        lc = d["l_topic"].value_counts().reindex(range(k_l), fill_value=0)
        al = pd.crosstab(d["l_topic"], d["g_topic"]).reindex(index=range(k_l),
                                                              columns=range(k_g), fill_value=0)
        rows = []
        for j in range(k_l):
            tot = al.loc[j].sum()
            rows.append({"id": j, "name": names["local"][s][str(j)],
                         "kw": words.get("local", {}).get(s, {}).get(str(j), [])[:10],
                         "n": int(lc[j]),
                         "align": [round(float(v / tot), 4) if tot else None
                                   for v in al.loc[j]]})
        local[s] = rows
    year_counts = {}
    for s in SOURCES:
        d = df[df["source"] == s]
        t = pd.crosstab(d["year"], d["g_topic"]).reindex(columns=range(k_g), fill_value=0)
        year_counts[s] = {"years": [int(y) for y in t.index],
                          "counts": t.to_numpy().astype(int).tolist()}
    # agenda change, first vs last 4 covered years (same windows as the shift-share)
    changes = {}
    for s in SOURCES:
        d = df[(df["source"] == s) & (df["year"] < 2026)]
        y0, y1 = d["year"].min(), d["year"].max()
        a = d[d["year"] <= y0 + 3]["g_topic"].value_counts(normalize=True)
        b = d[d["year"] >= y1 - 3]["g_topic"].value_counts(normalize=True)
        diff = (b.reindex(range(k_g), fill_value=0) - a.reindex(range(k_g), fill_value=0)) * 100
        changes[s] = {"p0": f"{y0}–{y0 + 3}", "p1": f"{y1 - 3}–{y1}",
                      "pts": [round(float(v), 2) for v in diff]}
    out = {"global": glob, "local": local, "year_counts": year_counts, "changes": changes,
           "short_id": k_g - 1}
    if p1:
        out["jsd_pairs"] = p1.get("agenda_jsd_mean_by_pair")
        out["jsd_slope"] = p1.get("agenda_jsd_slope_decade_2007_2019")
        out["dict_coverage"] = p1.get("dictionary_coverage_any")
    return out


# ------------------------------------------------------------------ emotion aggregates
def cells(df: pd.DataFrame) -> list:
    """(source, topic, year) sums so that any pooling is exact in the browser."""
    agg = {"n": ("z_valence", "size")}
    for ax in AXES:
        df[f"zz_{ax}"] = df[f"z_{ax}"] ** 2
        agg[f"s_{ax}"] = (f"z_{ax}", "sum")
        agg[f"q_{ax}"] = (f"zz_{ax}", "sum")
    g = df.groupby(["s", "g_topic", "year"]).agg(**agg).reset_index()
    return [[int(r.s), int(r.g_topic), int(r.year), int(r.n), round(r.s_valence, 3),
             round(r.q_valence, 3), round(r.s_arousal, 3), round(r.q_arousal, 3)]
            for r in g.itertuples()]


def local_cells(df: pd.DataFrame) -> dict:
    out = {}
    for s in SOURCES:
        d = df[df["source"] == s]
        g = d.groupby("l_topic").agg(n=("z_valence", "size"), v=("z_valence", "mean"),
                                     a=("z_arousal", "mean"))
        out[s] = {int(k): {"n": int(r.n), "v": round(r.v, 4), "a": round(r.a, 4)}
                  for k, r in g.iterrows()}
    return out


def shift_share_block(df: pd.DataFrame, res: dict) -> dict:
    """Bennet decomposition per parliament for every pair of 5-year periods with support,
    plus the pipeline's two windows (with its bootstrap CIs)."""
    out = {}
    for ax in AXES:
        out[ax] = {}
        y = df[f"z_{ax}"].to_numpy()
        pipe = {(r["source"], r["window"]): r for r in res[ax]["shift_share"]}
        for s in SOURCES:
            m = (df["source"] == s).to_numpy()
            ds = df[m]
            ys = y[m]
            topic = ds["g_topic"].to_numpy()
            entry = {"pairs": {}, "windows": {}}
            per = ds["period"].to_numpy()
            ok = [p for p in range(len(PERIOD_EDGES) - 1) if (per == p).sum() >= MIN_PERIOD_N]
            for i, p0 in enumerate(ok):
                for p1 in ok[i + 1:]:
                    sel = np.isin(per, [p0, p1])
                    r = stats.shift_share(topic[sel], ys[sel], per[sel], p0, p1)
                    entry["pairs"][f"{p0}-{p1}"] = pack_ss(r)
            yr = ds["year"].to_numpy()
            for w in ("full", "common"):
                pr = pipe.get((s, w))
                if not pr:
                    continue
                a0, a1 = map(int, pr["p0"].split("-"))
                b0, b1 = map(int, pr["p1"].split("-"))
                pp = np.where((yr >= a0) & (yr <= a1), 0, np.where((yr >= b0) & (yr <= b1), 1, -1))
                sel = pp >= 0
                r = stats.shift_share(topic[sel], ys[sel], pp[sel], 0, 1)
                assert abs(r["total"] - pr["total"]) < 1e-6, "pipeline shift-share mismatch"
                e = pack_ss(r)
                e.update({"p0": pr["p0"], "p1": pr["p1"], "ci_total": pr["ci_total"],
                          "ci_composition": pr["ci_composition"], "ci_within": pr["ci_within"]})
                entry["windows"][w] = e
            entry["periods"] = ok
            out[ax][s] = entry
    return out


def pack_ss(r: dict) -> dict:
    bt = r["by_topic"]
    initial = float((bt["share0"] * bt["mean0"]).sum())
    return {"initial": initial, "total": r["total"], "composition": r["composition"],
            "within": r["within"],
            "by_topic": {int(k): [float(v.composition), float(v.within), float(v.share0),
                                  float(v.share1), float(v.mean0), float(v.mean1)]
                         for k, v in bt.iterrows()}}


def explained_block(res: dict) -> dict:
    keys = ["lambda", "shapley_r2", "subset_r2", "r2_main_holdout", "r2_full_holdout",
            "r2_main_oof", "shapley_r2_dedup", "r2_main_oof_dedup", "r2_full_insample",
            "r2_full_oof", "r2_plus_topic_x_source",
            "r2_plus_source_x_time", "r2_plus_topic_x_period", "share_extreme",
            "top5_raw_low_ced", "top5_ced_mid_raw", "n_cells_tested", "topic_profile_corr",
            "trajectory_corr", "trend_raw", "trend_constant_mix", "ced_by_source",
            "ced_sd_trend", "ced_by_topic"]
    return {ax: {k: res[ax][k] for k in keys if k in res[ax]} for ax in AXES}


def series_block(res: dict) -> dict:
    out = {}
    for ax in AXES:
        cm = pd.DataFrame(res[ax]["constant_mix"])
        sd = pd.DataFrame(res[ax]["ced_sd_by_source_year"])
        out[ax] = {}
        for s in SOURCES:
            c = cm[cm["source"] == s].sort_values("t")
            d = sd[sd["source"] == s].sort_values("year")
            out[ax][s] = {"years": c["t"].astype(int).tolist(), "raw": c["raw"].tolist(),
                          "cm": c["constant_mix"].tolist(), "n": c["n"].astype(int).tolist(),
                          "ced_years": d["year"].astype(int).tolist(),
                          "ced_sd": d["sd"].tolist(), "ced_n": d["n"].astype(int).tolist()}
    return out


def profile_block(res: dict) -> dict:
    out = {}
    for ax in AXES:
        out[ax] = [{"id": int(r["topic"]), "z": r[f"{ax}_z"], "zmin": r[f"{ax}_z_min_src"],
                    "zmax": r[f"{ax}_z_max_src"], "hi10": r[f"{ax}_hi10"],
                    "lo10": r[f"{ax}_lo10"], "n": int(r["n"])} for r in res[ax]["topic_profile"]]
    return out


def distributions(df: pd.DataFrame) -> dict:
    """Histogram of raw scores of comparable speeches: same parliament, same global topic."""
    out = {}
    for ax in AXES:
        lo, hi = np.percentile(df[ax], [0.5, 99.5])
        edges = np.linspace(lo, hi, 41)
        h = {}
        for (s, k), g in df.groupby(["s", "g_topic"]):
            c, _ = np.histogram(np.clip(g[ax], lo, hi), edges)
            h[f"{s}|{k}"] = c.astype(int).tolist()
        out[ax] = {"edges": [round(float(e), 4) for e in edges], "h": h}
    return out


# ------------------------------------------------------------------ speeches
INSTITUTION = set("""Speaker Deputy President Président Présidente Chairman Chair Minister
Ministre Secretary State Prime House Commons Lords Senate Sénat Assemblée Congress United
States Kingdom European Union Government Gouvernement Rapporteur Rapporteure Commission
Committee Republic République France Britain America American National Nationale Act Bill
Madam Mr Mrs Ms Madame Monsieur Clerk General Mesdames Messieurs Chers Members Member Hon
Gentleman Lady Friend Right Honourable Opposition Leader Majesty Her His Royal Defence Health
Home Office Treasury Exchequer Chancellor January February March April May June July August
September October November December Janvier Février Mars Avril Mai Juin Juillet Août Septembre
Octobre Novembre Décembre I Je Nous We The Le La Les Il Elle Mais And But""".split())  # noqa: SIM905
CAP = r"[A-ZÉÈÀÂÎÔ][\w'’-]+"
CAP2 = re.compile(rf"\b({CAP})\s+({CAP})\b")
TITLE = re.compile(rf"\b(M\.|MM\.|Mme|Mmes|Mr\.?|Mrs\.?|Ms\.?|Madame|Monsieur|madame|monsieur|"
                   rf"Senator|Sénateur|sénateur|Congressman|Congresswoman|Representative|"
                   rf"Dr\.?)\s+((?:{CAP})(?:\s+{CAP})*)")


def risky_names(text: str) -> bool:
    """True if two consecutive capitalised words remain that are not institution words."""
    t = TITLE.sub(lambda m: m.group(1), text)
    return any(a not in INSTITUTION and b not in INSTITUTION for a, b in CAP2.findall(t))


def mask(text: str, n: int) -> str:
    """Excerpt with every name after a title masked ("Mr. Speaker" is kept)."""
    def sub(m):
        return m.group(0) if m.group(2).split()[0] in INSTITUTION else f"{m.group(1)} [X]"
    t = TITLE.sub(sub, text)
    return t[:n] + ("…" if len(t) > n else "")


def speech_sample(df: pd.DataFrame, per_cat: int, per_topic: int, seed: int,
                  with_text: bool) -> list:
    """Documented sample: per parliament, `per_cat` speeches of each illustrative category,
    plus `per_topic` random speeches per (parliament, global topic)."""
    rng = np.random.default_rng(seed)
    text = pd.read_parquet(CACHE / "base.parquet", columns=["id", "clean_text"])
    text = text.set_index("id")["clean_text"]
    short = df["n_words"] <= 170
    readable = short & ~df["id"].map(text).map(risky_names)
    subst = readable & (df["n_words"] >= 18) & (df["is_formula"] == 0) & (
        df["n_copies_norm"] <= 1) & (df["g_topic"] < df["g_topic"].max())
    cats = {}
    for ax, k in (("arousal", "a"), ("valence", "v")):
        p, z = df[f"pct_{ax}"], df[f"zced_{ax}"]
        # high raw yet expected: in practice short interjections, so any length is allowed
        cats[f"{k}_hiraw_typical"] = readable & (p >= 0.95) & (z.abs() < 0.5)
        cats[f"{k}_midraw_unusual"] = subst & p.between(0.35, 0.75) & (z >= 2)
        cats[f"{k}_below_context"] = subst & (z <= -2)
    cats["typical"] = subst & (df["zced_arousal"].abs() < 0.25) & (
        df["zced_valence"].abs() < 0.25)
    chosen: dict[int, set] = {}
    for c, m in cats.items():
        for s in SOURCES:
            cand = df.index[m & (df["source"] == s)]
            for i in rng.choice(cand, size=min(per_cat, len(cand)), replace=False):
                chosen.setdefault(i, set()).add(c)
    for (s, k), g in df[subst].groupby(["source", "g_topic"]):
        for i in rng.choice(g.index, size=min(per_topic, len(g)), replace=False):
            chosen.setdefault(i, set())
    out = []
    for i, tags in chosen.items():
        r = df.loc[i]
        item = {"id": int(r["id"]), "s": int(r["s"]), "year": int(r["year"]),
                "g": int(r["g_topic"]), "l": int(r["l_topic"]), "nw": int(r["n_words"]),
                "tags": sorted(tags)}
        for ax, k in (("valence", "v"), ("arousal", "a")):
            item[k] = {"y": r[ax], "pct": r[f"pct_{ax}"], "base": r[f"base_{ax}"],
                       "exp": r[f"exp_{ax}"], "ced": r[f"ced_{ax}"], "zced": r[f"zced_{ax}"],
                       "c": [r[f"c_{ax}_{c}"] for c in COMP]}
            recon = item[k]["base"] + sum(item[k]["c"]) + item[k]["ced"]
            assert abs(recon - item[k]["y"]) < 1e-6, "decomposition does not rebuild the score"
        if with_text:
            item["text"] = mask(text[r["id"]], 700)
        out.append(rnd(item, 7))
    out.sort(key=lambda d: (d["s"], d["g"], d["year"], d["id"]))
    return out


# ------------------------------------------------------------------ robustness
def robustness(inst: str) -> dict:
    out = {"method_comparison": load_json(REP / "phase1_method_comparison.json"),
           "phase4": load_json(REP / "phase4_robustness.json"), "instruments": {}}
    for name, reg in instruments.REGISTRY.items():
        r = load_json(REP / f"results_{name}.json")
        if not r:
            continue
        row = {"family": reg.family, "lb_ccc": list(reg.lb)}
        for ax in AXES:
            R = r[ax]
            row[ax] = {"topic_z": {int(t["topic"]): t[f"{ax}_z"] for t in R["topic_profile"]},
                       "shapley_r2": R.get("shapley_r2"), "r2_full_oof": R.get("r2_full_oof"),
                       "trend_raw": {t["source"]: t["slope_decade"] for t in R["trend_raw"]},
                       "shift_share_full": {t["source"]: [t["total"], t["composition"],
                                                          t["within"]]
                                            for t in R["shift_share"] if t["window"] == "full"}}
        out["instruments"][name] = row
    p4 = out.pop("phase4") or {}
    out["ced_overlap"] = p4.get("ced_overlap")
    out["breaks"] = (p4.get("breaks") or {}).get(inst)
    out["sensitivity"] = p4.get("sensitivity_final")
    out["extra"] = p4.get("extra_final")
    d = load_json(REP / f"results_{inst}_dict.json")   # organisers' 10 themes as topics
    if d:
        out["dict_topics"] = {ax: {k: d[ax].get(k) for k in ("shapley_r2", "r2_main_oof",
                                                             "r2_full_oof")} for ax in AXES}
    return out


def materials() -> list:
    """Copy the team's documents into site/materials/ when they exist; link only those."""
    items = []
    for fname, label, desc in (("white_book.pdf", "White Book", "1-page summary"),
                               ("scientific_paper.pdf", "Scientific Paper", "2-page paper")):
        src = REP / fname
        if src.exists():
            (SITE / "materials").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, SITE / "materials" / fname)
        if (SITE / "materials" / fname).exists():
            items.append({"label": label, "desc": desc, "href": f"materials/{fname}"})
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True,
                             text=True, cwd=config.ROOT, check=True).stdout.strip()
        m = re.match(r"git@github\.com:(.+?)(\.git)?$", url) or re.match(
            r"https://github\.com/(.+?)(\.git)?$", url)
        if m:
            items.append({"label": "Project repository", "desc": "code (LGPL-3.0)",
                          "href": f"https://github.com/{m.group(1)}"})
    except (OSError, subprocess.CalledProcessError):
        pass
    return items


# ------------------------------------------------------------------ main
def bundle():
    """site/prism.html: CSS, app and data inlined (Plotly and fonts still from CDN)."""
    html = (SITE / "index.html").read_text(encoding="utf-8")
    css = (SITE / "assets" / "style.css").read_text(encoding="utf-8")
    js = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
    data = (SITE / "data" / "prism-data.js").read_text(encoding="utf-8")
    head, payload = data.split("window.PRISM_DATA = ", 1)
    d = json.loads(payload.rstrip().rstrip(";"))
    # a single file cannot carry materials/*.pdf: keep only links that still resolve
    d["materials"] = [m for m in d["materials"] if m["href"].startswith("https://")]
    data = head + "window.PRISM_DATA = " + json.dumps(d, ensure_ascii=False,
                                                       separators=(",", ":")) + ";\n"
    html = html.replace('<link rel="stylesheet" href="assets/style.css">',
                        f"<style>\n{css}\n</style>")
    html = html.replace('<script src="data/prism-data.js"></script>',
                        f"<script>\n{data}\n</script>")
    html = html.replace('<script src="assets/app.js"></script>', f"<script>\n{js}\n</script>")
    v7 = (SITE / "assets" / "v7.js").read_text(encoding="utf-8")
    html = html.replace('<script src="assets/v7.js"></script>', f"<script>\n{v7}\n</script>")
    (SITE / "prism.html").write_text(html, encoding="utf-8")
    print(f"wrote {SITE / 'prism.html'} ({len(html) / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", default="final")
    ap.add_argument("--per-cat", type=int, default=6)
    ap.add_argument("--per-topic", type=int, default=2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--bundle", action="store_true")
    a = ap.parse_args()

    res = load_json(REP / f"results_{a.instrument}.json")
    if res is None:
        raise SystemExit(f"missing reports/task2/results_{a.instrument}.json "
                         "(run scripts/task2_emotion.py first)")
    names = load_json(REP / "topic_names.json")
    words = load_json(REP / "phase1_topic_words.json") or {}
    df = load_frame(a.instrument)
    data = {
        "meta": meta(df, a.instrument, res),
        "topics": topics_block(df, names, words, load_json(REP / "phase1_results.json")),
        "cells": cells(df),
        "local_cells": local_cells(df),
        "profile": profile_block(res),
        "series": series_block(res),
        "shift_share": shift_share_block(df, res),
        "explained": explained_block(res),
        "dist": distributions(df),
        "speeches": speech_sample(df, a.per_cat, a.per_topic, a.seed, not a.no_text),
        "comp_names": COMP,
        "robustness": robustness(a.instrument),
        "materials": materials(),
    }
    data["meta"]["has_text"] = not a.no_text
    out = SITE / "data" / "prism-data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rnd(data), ensure_ascii=False, separators=(",", ":"))
    out.write_text("/* generated by scripts/prism_export.py — do not edit */\n"
                   f"window.PRISM_DATA = {payload};\n")
    print(f"wrote {out} ({len(payload) / 1e6:.2f} MB, {len(data['speeches'])} speeches)")
    if a.bundle:
        bundle()


if __name__ == "__main__":
    main()
