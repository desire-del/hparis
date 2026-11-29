# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Robust single-command prediction entry point for live evaluation.

Streams test CSVs in chunks using `model.required_columns()` (`usecols`) and validates
schema, finiteness, and `[0, 1]` bounds (`docs/LIVE_EVAL.md`: 10k rows in ~22s on CPU,
under 1-2 GB RAM). Consumes any saved scorer exposing `required_columns()` and `predict(df)`:
`models/ensemble*.joblib` (v6, default) or `models/v7_mimic.joblib` (`hparis.v7_mimic`).

    python -m hparis.live_predict --nrows 10000 --out submissions/live.csv
    python -m hparis.live_predict --model models/v7_mimic.joblib --nrows 10000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble import ENSEMBLE_FILE


def validate_submission(sub: pd.DataFrame, expected_rows: int | None = None) -> None:
    """Verify submission schema, row count, absence of NaN/inf and [0, 1] bounds."""
    expected_cols = [config.ID_COL, *config.TARGETS]
    if list(sub.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(sub.columns)}")
    if len(sub) == 0:
        raise ValueError("Submission has 0 rows")
    if expected_rows is not None and len(sub) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(sub)}")
    if sub[config.ID_COL].isna().any():
        raise ValueError("Submission contains missing ids")
    vals = sub[config.TARGETS].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Submission contains NaN or non-finite predictions")
    if (vals < 0.0).any() or (vals > 1.0).any():
        raise ValueError(
            f"Predictions out of [0, 1] bounds: min={vals.min():.4f}, max={vals.max():.4f}"
        )


def load_model(path: Path) -> object:
    """Load a saved scorer and check it has the two methods the live run needs."""
    model = joblib.load(path)
    for method in ("required_columns", "predict"):
        if not callable(getattr(model, method, None)):
            raise TypeError(f"{path} holds a {type(model).__name__} without `{method}()`")
    return model


def predict_csv(
    model: object,
    csv_path: Path,
    nrows: int | None = 10_000,
    chunksize: int = 2_000,
) -> pd.DataFrame:
    """Read only required columns in chunks, predict, validate and return submission."""
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    limit = None if nrows is None or nrows <= 0 else nrows
    cols = model.required_columns()
    parts: list[pd.DataFrame] = []
    total_rows = 0
    for chunk in pd.read_csv(csv_path, usecols=cols, nrows=limit, chunksize=chunksize):
        preds = model.predict(chunk)
        part = preds[config.TARGETS].reset_index(drop=True)
        part.insert(0, config.ID_COL, chunk[config.ID_COL].to_numpy())
        parts.append(part)
        total_rows += len(chunk)
    if not parts:
        raise ValueError(f"No rows read from {csv_path}")
    sub = pd.concat(parts, ignore_index=True)
    validate_submission(sub, expected_rows=total_rows)
    return sub


def main(argv: list[str] | None = None) -> None:
    """Load the fitted scorer, predict in chunks, validate and save CSV."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, default=ENSEMBLE_FILE)
    p.add_argument("--input", type=Path, default=config.DATA_RAW / f"{config.TEST_FILE}.csv")
    p.add_argument("--nrows", type=int, default=10_000, help="rows to predict (<=0 for all)")
    p.add_argument("--chunksize", type=int, default=2_000, help="rows per chunk")
    p.add_argument("--out", type=Path, default=config.SUBMISSIONS_DIR / "live.csv")
    args = p.parse_args(argv)

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    t0 = time.perf_counter()
    model = load_model(args.model)
    t_load = time.perf_counter() - t0
    sub = predict_csv(model, args.input, nrows=args.nrows, chunksize=args.chunksize)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    t_total = time.perf_counter() - t0
    print(f"{len(sub)} predictions -> {args.out} (load={t_load:.2f}s, total={t_total:.2f}s)")


if __name__ == "__main__":
    main()
