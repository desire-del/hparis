# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 (international prize): compare parliaments without biasing the measure.

Raw means per parliament mix real differences with measurement artefacts: speech length,
NRC coverage (the share of words the lexicon knows) and translation (French and Italian
speeches are scored through an English translation). We therefore report, per parliament:
- the raw mean score;
- an adjusted mean: residual after regressing the score on log length and NRC coverage
  (fitted on all parliaments together), plus the grand mean;
- the yearly adjusted series, for the site.
Italy has no `source` column and is scored with the NRC component only, so its level is
the least comparable: it is flagged as such. Descriptive, not causal.

    python -m hparis.compare --per-source 20000
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from hparis import config

CONTROLS = ["log_n_words", "nrc_word_coverage"]
ITALY = "italia"


def sample_italy(n: int, columns: list[str], chunksize: int = 100_000) -> pd.DataFrame:
    """Random sample of Italian speeches (the file has no id nor source column)."""
    path = config.DATA_RAW / f"{config.ITALIA_FILE}.csv"
    rng = np.random.default_rng(config.SEED)
    parts = [c.sample(frac=0.03, random_state=int(rng.integers(1 << 31)))
             for c in pd.read_csv(path, usecols=columns, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True)
    return df.sample(min(n, len(df)), random_state=config.SEED).reset_index(drop=True)


def adjust(df: pd.DataFrame, target: str) -> pd.Series:
    """Score net of length and lexicon coverage, put back on the original scale."""
    x = df[CONTROLS].to_numpy()
    fit = LinearRegression().fit(x, df[target])
    return df[target] - fit.predict(x) + df[target].mean()


def compare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-parliament table (raw vs adjusted) and yearly adjusted series."""
    df = df.copy()
    for t in config.TARGETS:
        df[f"adj_{t}"] = adjust(df, t)
    val, aro = config.TARGETS
    table = df.groupby("parliament").agg(
        n=(val, "size"), valence_raw=(val, "mean"), valence_adj=(f"adj_{val}", "mean"),
        arousal_raw=(aro, "mean"), arousal_adj=(f"adj_{aro}", "mean"),
        mean_words=("log_n_words", lambda s: float(np.expm1(s).mean())),
        nrc_coverage=("nrc_word_coverage", "mean"))
    yearly = df.groupby(["parliament", "year"]).agg(
        valence=(f"adj_{val}", "mean"), arousal=(f"adj_{aro}", "mean"), n=(val, "size"))
    yearly = yearly[yearly.n >= 20].round(4)
    series: dict = {}
    for (parl, year), row in yearly.iterrows():
        series.setdefault(parl, {})[int(year)] = row.to_dict()
    return table, series


def main() -> None:
    """Score samples of the four parliaments and Italy, print and save the comparison."""
    from hparis.ensemble import COLUMNS, EnsembleScorer, sample_train

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-source", type=int, default=20_000)
    args = p.parse_args()

    cols = [*COLUMNS, "date", *CONTROLS]
    model = EnsembleScorer.load()
    train = sample_train(args.per_source, columns=cols)
    italy = sample_italy(args.per_source, [c for c in cols if c not in (config.ID_COL, "source")])
    frames = []
    for df, parl in ((train, train["source"]), (italy, pd.Series(ITALY, index=italy.index))):
        scored = model.predict(df).assign(parliament=parl.to_numpy())
        scored["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
        frames.append(scored.join(df[CONTROLS]))
    table, series = compare(pd.concat(frames, ignore_index=True).dropna(subset=["year"]))
    print(table.round(4).to_string())
    print("note: italia is scored with the NRC component only (least comparable level)")
    out = config.DATA_PROCESSED / "parliaments_yearly.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(series), "utf-8")
    print(f"yearly series -> {out}")


if __name__ == "__main__":
    main()
