# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Write a submission with an unsupervised method. No training happens here.

    python -m hparis.unsup_predict --method shrink                 # full test set
    python -m hparis.unsup_predict --method shrink --nrows 10000   # live evaluation
    python -m hparis.unsup_predict --method nrc --name sample_x_test
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from hparis import config
from hparis.data import load
from hparis.lexicon import METHODS, NEEDED_COLS, NRCShrinkage
from hparis.unsup_fit import PARAMS_FILE

CHOICES = sorted([*METHODS, "ensemble", "distant", "distant_combo"])


def build_model(method: str, params_path: Path):
    """Return a ready-to-predict model; fitted ones are loaded, never refitted."""
    if method == "ensemble":
        from hparis.ensemble import EnsembleScorer

        return EnsembleScorer.load()
    if method == "distant":
        from hparis.distant import DistantStudent

        return DistantStudent.load()
    if method == "distant_combo":
        from hparis.distant import DistantCombo

        return DistantCombo.load()
    if method == "shrink":
        return NRCShrinkage.load(params_path)
    return METHODS[method]()


def needed_columns(method: str, model=None) -> list[str] | None:
    """Columns to read: the ensemble and distant models declare their own inputs."""
    if method in ("distant", "distant_combo"):
        return model.needed_columns() if model is not None else None
    if method == "ensemble" and model is not None:
        return model.required_columns()
    extra = [config.TEXT_COL] if method == "ensemble" else []
    return [config.ID_COL, *NEEDED_COLS, *extra]


def to_submission(ids: pd.Series, scores: pd.DataFrame) -> pd.DataFrame:
    """Submission frame: id + one column per target, in the template order."""
    sub = scores[config.TARGETS].reset_index(drop=True)
    sub.insert(0, config.ID_COL, ids.to_numpy())
    return sub


def check_against_template(sub: pd.DataFrame) -> None:
    """When predicting the full test set, every template id must get a prediction."""
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=[config.ID_COL])
    merged = template.merge(sub, on=config.ID_COL, how="left")
    missing = int(merged[config.TARGETS].isna().any(axis=1).sum())
    assert missing == 0, f"{missing} template ids have no prediction"


def main() -> None:
    """Load the needed columns, predict and write submissions/<method>_<timestamp>.csv."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", choices=CHOICES, default="shrink")
    p.add_argument("--name", default=config.TEST_FILE, help="dataset name in data/raw")
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--params", type=Path, default=PARAMS_FILE)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    start = time.perf_counter()
    model = build_model(args.method, args.params)
    df = load(args.name, columns=needed_columns(args.method, model), nrows=args.nrows)
    sub = to_submission(df[config.ID_COL], model.predict(df))
    if args.name == config.TEST_FILE and args.nrows is None:
        check_against_template(sub)

    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    out = args.output or config.SUBMISSIONS_DIR / (
        f"{args.method}_{datetime.now():%Y%m%d_%H%M}.csv"
    )
    sub.to_csv(out, index=False)
    print(f"{len(sub)} predictions -> {out} ({time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    main()
