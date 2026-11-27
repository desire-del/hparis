# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reproduce the figures of docs/DATA_AUDIT.md.

    PYTHONPATH=src python scripts/audit_data.py                # needs `make parquet` first
    PYTHONPATH=src python scripts/audit_data.py --adversarial  # + adversarial validation

A few minutes in total (~12 CPU-min with --adversarial on a 12-core laptop).

Prints aggregates only: never prints speech text (contest rules, Art. 7 bis / 13).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from hparis import config
from hparis.data import feature_columns, load

META = [config.ID_COL, "date", "source"]


def section(title: str) -> None:
    print(f"\n=== {title}")


def text_stats(name: str, text: pd.Series) -> pd.Series:
    words = text.str.count(r"\S+")
    dup = text.duplicated(keep=False)
    print(f"{name:7s} rows={len(text):>9,}  median words={words.median():>4.0f}  "
          f"max chars={text.str.len().max():,}  <5 words={words.lt(5).mean():.1%}  "
          f"rows with duplicated text={dup.mean():.1%}")
    return words


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame, feats: list[str], n: int = 150_000) -> float:
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    a, b = a.sample(min(n, len(a)), random_state=0), b.sample(min(n, len(b)), random_state=0)
    X = pd.concat([a[feats], b[feats]])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = LGBMClassifier(n_estimators=200, num_leaves=63, verbose=-1)
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adversarial", action="store_true")
    args = ap.parse_args()

    train, test = load(config.TRAIN_FILE), load(config.TEST_FILE)
    italia = load(config.ITALIA_FILE)
    template = pd.read_csv(config.SUBMISSION_TEMPLATE)
    sample_ids = load("sample_x_test", columns=[config.ID_COL])[config.ID_COL]

    section("Shapes")
    for name, df in [("train", train), ("test", test), ("italia", italia)]:
        print(f"{name:7s} {df.shape}")
    print("train targets file present:", config.Y_TRAIN_FILE.exists())

    section("Ids")
    print("train ids unique/contiguous:", train.id.is_unique, train.id.min(), train.id.max())
    print("test ids unique/contiguous:", test.id.is_unique, test.id.min(), test.id.max())
    print("train ∩ test ids:", len(set(train.id) & set(test.id)))
    print("test ids == submission template ids (same order):", test.id.equals(template.id))
    print("sample_x_test ids ⊂ train:", set(sample_ids) <= set(train.id),
          "| ⊂ test:", set(sample_ids) <= set(test.id))

    section("Source balance (%)")
    print(pd.concat({s: d.source.value_counts(normalize=True).mul(100).round(2)
                     for s, d in [("train", train), ("test", test)]}, axis=1).to_string())
    print("train sorted by source:", (train.source != train.source.shift()).sum() == 4)

    section("Dates")
    for name, df in [("train", train), ("test", test), ("italia", italia)]:
        d = pd.to_datetime(df.date, errors="coerce", format="%Y-%m-%d")
        print(f"{name:7s} {d.min().date()} -> {d.max().date()}  unparseable={d.isna().sum()}")
    yr = lambda df: pd.to_datetime(df.date, errors="coerce").dt.year.value_counts(normalize=True)
    print("max |train% - test%| per year:", f"{(yr(train) - yr(test)).abs().max() * 100:.3f} pt")

    section("Texts")
    for name, df in [("train", train), ("test", test), ("italia", italia)]:
        text_stats(name, df[config.TEXT_COL])
    norm = lambda s: s.str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    exact = test[config.TEXT_COL].isin(set(train[config.TEXT_COL]))
    loose = norm(test[config.TEXT_COL]).isin(set(norm(train[config.TEXT_COL])))
    print(f"test rows with exact text in train: {exact.mean():.2%} | "
          f"after lowercase/punctuation normalisation: {loose.mean():.2%}")

    section("Features")
    feats = feature_columns(train)
    X = train[feats]
    print("n features:", len(feats), "| NaN:", int(X.isna().sum().sum()),
          "| inf:", int(np.isinf(X).sum().sum()))
    nun = X.nunique()
    print("constant:", nun[nun <= 1].index.tolist())
    print("binary:", nun[nun == 2].index.tolist())
    same = [(a, b) for a, b in [("nrc_A_fraction_above_060", "ctx_high_arousal_fraction")]
            if np.allclose(X[a], X[b])]
    print("identical columns:", same)
    print(f"no NRC hit (nrc_* fall back to 0.5): {(X.nrc_hit_count_log == 0).mean():.1%}")
    print("missing in italia:", sorted(set(feats) - set(italia.columns)))

    if args.adversarial:
        section("Adversarial validation (AUC 0.5 = indistinguishable)")
        dedup = lambda df: df.drop_duplicates(config.TEXT_COL)
        print(f"train vs test (all rows):       {adversarial_auc(train, test, feats):.3f}")
        print(f"train vs test (distinct texts): "
              f"{adversarial_auc(dedup(train), dedup(test), feats):.3f}")
        print(f"train vs italia:                {adversarial_auc(train, italia, feats):.3f}")


if __name__ == "__main__":
    main()
