# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Small human-annotated reference set, our only ground truth (see docs/ANNOTATION_GUIDE.md).

1. `make-batch`: draw N speeches stratified by parliament x length, give each one to two
   annotators, and write one CSV per annotator in data/annotation/ (gitignored: it contains
   speech texts, which must not leave the team).
2. The team fills the `valence` and `arousal` columns (1 to 5).
3. `score`: inter-annotator agreement (ICC), then Spearman of each method against the
   mean human rating.

    python -m hparis.annotation make-batch --n 300 --annotators 6
    python -m hparis.annotation score
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis import config

ANNOTATION_DIR = config.ROOT / "data" / "annotation"
RATING_COLS = ["valence", "arousal"]
RATING_TO_TARGET = dict(zip(RATING_COLS, config.TARGETS))
RATERS_PER_ITEM = 2
N_LENGTH_BINS = 3


def draw_items(df: pd.DataFrame, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """Stratified draw: same count per (parliament, length tercile) cell."""
    length_bin = pd.qcut(df["log_n_words"].rank(method="first"), N_LENGTH_BINS, labels=False)
    n_cells = df.groupby([df["source"], length_bin]).ngroups
    per_cell = int(np.ceil(n / n_cells))
    # Shuffle once, then keep the first rows of each cell: a seeded stratified sample.
    shuffled = df.assign(_bin=length_bin).sample(frac=1, random_state=seed)
    drawn = shuffled.groupby(["source", "_bin"]).head(per_cell)
    drawn = drawn.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    # Anonymous item ids: annotators see neither the dataset id nor the parliament.
    drawn.insert(0, "item", [f"T{i:04d}" for i in range(len(drawn))])
    return drawn[["item", config.ID_COL, "source", config.TEXT_COL]]


def assign(items: pd.DataFrame, n_annotators: int) -> pd.DataFrame:
    """Give each item to RATERS_PER_ITEM distinct annotators, balancing the workload."""
    if n_annotators < RATERS_PER_ITEM:
        raise ValueError(f"need at least {RATERS_PER_ITEM} annotators")
    rows = []
    for i, item in enumerate(items.itertuples(index=False)):
        for r in range(RATERS_PER_ITEM):
            # Rotating offsets give every annotator the same load and varied partners.
            annotator = (i + r * (1 + i // n_annotators % (n_annotators - 1))) % n_annotators
            rows.append({"annotator": f"A{annotator + 1}", **item._asdict()})
    return pd.DataFrame(rows)


def write_batch(assigned: pd.DataFrame) -> None:
    """One CSV per annotator (text + empty rating columns) and a private key file."""
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    key = assigned[["item", config.ID_COL, "source"]].drop_duplicates()
    key.to_csv(ANNOTATION_DIR / "key.csv", index=False)
    for annotator, part in assigned.groupby("annotator"):
        sheet = part[["item", config.TEXT_COL]].assign(valence="", arousal="", comment="")
        sheet.to_csv(ANNOTATION_DIR / f"{annotator}.csv", index=False, encoding="utf-8-sig")
    print(f"{key.shape[0]} items, {assigned.annotator.nunique()} sheets -> {ANNOTATION_DIR}")


def load_ratings() -> pd.DataFrame:
    """Long table (annotator, item, valence, arousal) from the filled sheets."""
    sheets = []
    for path in sorted(ANNOTATION_DIR.glob("A*.csv")):
        sheet = pd.read_csv(path, encoding="utf-8-sig")
        sheets.append(sheet.assign(annotator=path.stem)[["annotator", "item", *RATING_COLS]])
    ratings = pd.concat(sheets, ignore_index=True)
    ratings[RATING_COLS] = ratings[RATING_COLS].apply(pd.to_numeric, errors="coerce")
    return ratings


def icc1(ratings: pd.DataFrame, col: str) -> float:
    """One-way random ICC(1,1): raters differ across items, as in our design.

    Computed on items rated by exactly RATERS_PER_ITEM annotators.
    """
    wide = ratings.dropna(subset=[col]).groupby("item")[col].apply(list)
    wide = np.array([v for v in wide if len(v) == RATERS_PER_ITEM], dtype=float)
    n, k = wide.shape
    grand = wide.mean()
    msb = k * ((wide.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msw = ((wide - wide.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def compare_to_humans(human: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each method score against the mean human rating, per axis.

    `human`: one row per item with columns id + RATING_COLS (mean over annotators).
    `scores`: id + one column per target for each method, named "<method>:<target>".
    """
    merged = human.merge(scores, on=config.ID_COL)
    rows = []
    for rating, target in RATING_TO_TARGET.items():
        for col in [c for c in scores.columns if c.endswith(f":{target}")]:
            rho = spearmanr(merged[rating], merged[col], nan_policy="omit").statistic
            rows.append({"axis": rating, "method": col.split(":")[0],
                         "spearman": float(rho), "n_items": int(merged[rating].notna().sum())})
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: make-batch or score."""
    from hparis.data import load
    from hparis.lexicon import NEEDED_COLS
    from hparis.unsup_fit import PARAMS_FILE
    from hparis.unsup_predict import build_model

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make-batch")
    mk.add_argument("--name", default="sample_x_test")
    mk.add_argument("--n", type=int, default=300)
    mk.add_argument("--annotators", type=int, default=6)
    sc = sub.add_parser("score")
    sc.add_argument("--name", default="sample_x_test")
    sc.add_argument("--methods", nargs="+", default=["nrc", "shrink"])
    args = p.parse_args()

    if args.cmd == "make-batch":
        cols = [config.ID_COL, "source", config.TEXT_COL, "log_n_words"]
        write_batch(assign(draw_items(load(args.name, columns=cols), args.n), args.annotators))
        return

    ratings = load_ratings()
    for col in RATING_COLS:
        print(f"ICC(1,1) {col}: {icc1(ratings, col):.3f}")
    key = pd.read_csv(ANNOTATION_DIR / "key.csv")
    human = ratings.groupby("item")[RATING_COLS].mean().reset_index().merge(key, on="item")
    df = load(args.name, columns=[config.ID_COL, *NEEDED_COLS])
    df = df[df[config.ID_COL].isin(human[config.ID_COL])]
    scores = df[[config.ID_COL]].copy()
    for method in args.methods:
        pred = build_model(method, PARAMS_FILE).predict(df)
        for target in config.TARGETS:
            scores[f"{method}:{target}"] = pred[target].to_numpy()
    print(compare_to_humans(human, scores).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
