# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2: emotion by theme, parliament and year, and emotion beyond what the theme explains.

Themes come from the provided dictionary (10 themes, FR / EN / IT terms). A speech belongs
to a theme when it contains one of its terms in its own language (whole-word, case
insensitive). Terms flagged as polysemous in the dictionary are left out to limit false
positives. A speech can belong to several themes.

"Excess emotion" = observed score minus the score expected from the theme and the
parliament alone (least squares on one-hot theme + parliament). Its mean per theme and
year shows where emotion rises beyond what the topic explains. Descriptive and
correlational only: no causal claim, and nobody is named.

    python -m hparis.themes --per-source 20000     # writes data/processed/themes_*.json
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from hparis import config

THEMES_FILE = config.DATA_RAW / "dictionnaire_thematiques_parlement.xlsx"
LANG_COLUMNS = {"fr": 1, "en": 2, "it": 3}  # columns of each theme sheet
SOURCE_LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en",
               "italia": "it"}
MIN_SPEECHES = 20  # cells with fewer speeches are not reported


def load_themes(path=THEMES_FILE) -> dict[str, dict[str, list[str]]]:
    """{theme: {lang: [terms]}} from the dictionary, without polysemous terms."""
    themes = {}
    for sheet, raw in pd.read_excel(path, sheet_name=None, header=None).items():
        rows = raw.iloc[3:]
        rows = rows[rows[5].isna()]  # column 5 = "Polysemique" flag
        name = re.sub(r"^\d+\s*", "", str(sheet)).strip()
        themes[name] = {lang: sorted({str(t).strip().lower() for t in rows[col].dropna()})
                        for lang, col in LANG_COLUMNS.items()}
    return themes


def compile_patterns(themes: dict) -> dict[str, dict[str, re.Pattern]]:
    """One whole-word regex per theme and language."""
    return {
        theme: {lang: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)",
                                 re.IGNORECASE)
                for lang, terms in by_lang.items() if terms}
        for theme, by_lang in themes.items()
    }


def assign_themes(texts: pd.Series, langs: pd.Series, patterns: dict) -> pd.DataFrame:
    """Boolean matrix speech x theme."""
    out = pd.DataFrame(False, index=texts.index, columns=list(patterns))
    for lang in langs.unique():
        idx = langs.index[langs == lang]
        for theme, by_lang in patterns.items():
            if lang in by_lang:
                out.loc[idx, theme] = texts.loc[idx].fillna("").str.contains(by_lang[lang])
    return out


def long_format(meta: pd.DataFrame, scores: pd.DataFrame, themes: pd.DataFrame) -> pd.DataFrame:
    """One row per (speech, theme it belongs to) with parliament, year and scores."""
    rows = themes.stack()
    rows = rows[rows].reset_index()
    rows.columns = ["row", "theme", "_"]
    out = rows[["row", "theme"]].join(meta, on="row").join(scores, on="row")
    return out.drop(columns="row")


def excess_emotion(long: pd.DataFrame, target: str) -> pd.Series:
    """Residual of `target` after theme + parliament fixed effects (least squares)."""
    x = pd.get_dummies(long[["theme", "parliament"]], drop_first=True, dtype=float)
    fit = LinearRegression().fit(x, long[target])
    return long[target] - fit.predict(x)


def aggregate(long: pd.DataFrame) -> dict:
    """Nested {parliament: {theme: {year: {valence, arousal, excess_*, n}}}} for the site."""
    val, aro = config.TARGETS
    long = long.assign(excess_valence=excess_emotion(long, val),
                       excess_arousal=excess_emotion(long, aro))
    grouped = long.groupby(["parliament", "theme", "year"]).agg(
        valence=(val, "mean"), arousal=(aro, "mean"), excess_valence=("excess_valence", "mean"),
        excess_arousal=("excess_arousal", "mean"), n=(val, "size"))
    grouped = grouped[grouped.n >= MIN_SPEECHES].round(4)
    out: dict = {}
    for (parl, theme, year), row in grouped.iterrows():
        out.setdefault(parl, {}).setdefault(theme, {})[int(year)] = row.to_dict()
    return out


def trend_table(long: pd.DataFrame, target: str) -> pd.DataFrame:
    """Per theme: slope per decade of the excess score over years (all parliaments)."""
    long = long.assign(excess=excess_emotion(long, target))
    rows = []
    for theme, g in long.groupby("theme"):
        yearly = g.groupby("year")["excess"].agg(["mean", "size"])
        yearly = yearly[yearly["size"] >= MIN_SPEECHES]
        if len(yearly) >= 5:
            slope = np.polyfit(yearly.index, yearly["mean"], 1)[0] * 10
            rows.append({"theme": theme, "slope_per_decade": slope, "years": len(yearly),
                         "speeches": int(yearly["size"].sum())})
    return pd.DataFrame(rows).sort_values("slope_per_decade", ascending=False)


def main() -> None:
    """Sample speeches, score them with the ensemble, assign themes, write aggregates."""
    from hparis.ensemble import COLUMNS, EnsembleScorer, sample_train

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-source", type=int, default=20_000)
    args = p.parse_args()

    df = sample_train(args.per_source, columns=[*COLUMNS, "date"])
    scores = EnsembleScorer.load().predict(df)
    meta = pd.DataFrame({"parliament": df["source"],
                         "year": pd.to_datetime(df["date"], errors="coerce").dt.year},
                        index=df.index)
    themes = assign_themes(df[config.TEXT_COL], df["source"].map(SOURCE_LANG),
                           compile_patterns(load_themes()))
    print("share of speeches with >=1 theme, by parliament:")
    print(themes.any(axis=1).groupby(df["source"]).mean().round(3).to_string())
    long = long_format(meta, scores, themes).dropna(subset=["year"])
    print(f"{len(long)} (speech, theme) pairs")
    for target in config.TARGETS:
        print(f"\nexcess {target.split('_')[0]} trend per decade, by theme:")
        print(trend_table(long, target).round(4).to_string(index=False))

    out_dir = config.DATA_PROCESSED
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "themes_aggregates.json").write_text(json.dumps(aggregate(long)), "utf-8")
    print(f"\naggregates -> {out_dir / 'themes_aggregates.json'}")


if __name__ == "__main__":
    main()
