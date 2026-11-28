# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Run the first preprocessing (src/hparis/preprocess.py) on the official files.

    make preprocess        # needs `make parquet` first; ~1 min, ~8 GB RAM

Writes data/processed/{x_train_final,x_test_final,x_Italia}_prep.parquet (gitignored).
Stops with an error if a row, an id or the submission order changes, if a provided column
gains a NaN, or if an exact fallback rule has an exception (see hparis.preprocess).
Prints aggregates only, never speech text (contest rules, Art. 7 bis / 13).
"""
from __future__ import annotations

import pandas as pd

from hparis import config
from hparis.data import feature_columns, load
from hparis.preprocess import (
    DEFAULT_RULES,
    add_default_flags,
    add_meta,
    add_text_keys,
    check_default_rules,
)

ID = config.ID_COL


def prepare(df: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    return add_default_flags(add_meta(df, source))


def report_and_write(name: str, df: pd.DataFrame, feats: list[str], out: str) -> None:
    """Run the checks, print a summary, write the parquet file."""
    nan = int(df[feats].isna().sum().sum())
    assert nan == 0, f"{name}: {nan} NaN appeared in provided columns"
    rates = check_default_rules(df)

    print(f"\n=== {name}: {len(df):,} rows, {df.shape[1]} columns")
    print(f"invalid dates: {int((~df['date_valid']).sum())} (year kept: "
          f"{int(df['year'].notna().sum()):,} rows have a year)")
    print("lang:", df["lang"].value_counts().to_dict())
    print("fallback flags: share of rows flagged | real values kept despite the condition")
    for rule, r in rates.iterrows():
        print(f"  {rule:24s} {r['flagged']:6.1%} | {int(r['exceptions'])}")
    print(f"rows whose text has other copies: {(df['n_copies'] > 1).mean():.1%} exact, "
          f"{(df['n_copies_norm'] > 1).mean():.1%} normalised | formulas: "
          f"{df['is_formula'].mean():.1%}")

    path = config.DATA_PROCESSED / f"{out}.parquet"
    df.to_parquet(path, index=False)
    print(f"-> {path.relative_to(config.ROOT)}")


def main() -> None:
    train, test = load(config.TRAIN_FILE), load(config.TEST_FILE)
    feats = feature_columns(train)
    missing = {c for _, cols, _ in DEFAULT_RULES.values() for c in cols} - set(feats)
    assert not missing, f"columns used by DEFAULT_RULES are missing: {missing}"
    train_ids = train[ID].to_numpy().copy()

    train, test = add_text_keys([prepare(train), prepare(test)])

    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[ID])
    assert (train[ID].to_numpy() == train_ids).all(), "train rows or order changed"
    assert (test[ID].to_numpy() == template[ID].to_numpy()).all(), \
        "test ids no longer match y_test_zero.csv (same ids, same order)"

    report_and_write("train", train, feats, config.TRAIN_PREP)
    report_and_write("test", test, feats, config.TEST_PREP)
    del train, test

    italia = load(config.ITALIA_FILE)
    n_rows = len(italia)
    (italia,) = add_text_keys([prepare(italia, source="italia")])
    assert len(italia) == n_rows, "italia rows changed"
    report_and_write("italia", italia, [c for c in feats if c in italia.columns],
                     config.ITALIA_PREP)


if __name__ == "__main__":
    main()
