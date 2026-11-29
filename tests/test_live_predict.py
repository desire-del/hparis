# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the live prediction entry point (hparis.live_predict)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.live_predict import main, predict_csv, validate_submission


class _DummyEnsemble:
    """Minimal picklable stand-in for EnsembleScorer."""

    def required_columns(self) -> list[str]:
        return [config.ID_COL, config.TEXT_COL, "source"]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        vals = np.linspace(0.2, 0.8, n)
        return pd.DataFrame(
            {config.TARGETS[0]: vals, config.TARGETS[1]: 1.0 - vals},
            index=df.index,
        )


def test_live_predict_chunked_and_cli(tmp_path) -> None:
    model_path = tmp_path / "ensemble.joblib"
    joblib.dump(_DummyEnsemble(), model_path)

    csv_path = tmp_path / "input.csv"
    df = pd.DataFrame(
        {
            config.ID_COL: [f"id_{i}" for i in range(10)],
            config.TEXT_COL: [f"Speech number {i}." for i in range(10)],
            "source": ["uk_commons" if i % 2 == 0 else "assemblee" for i in range(10)],
            "unused_col": np.arange(10),
        }
    )
    df.to_csv(csv_path, index=False)

    out_path = tmp_path / "out" / "live.csv"
    main(
        [
            "--model",
            str(model_path),
            "--input",
            str(csv_path),
            "--nrows",
            "7",
            "--chunksize",
            "3",
            "--out",
            str(out_path),
        ]
    )

    assert out_path.exists()
    sub = pd.read_csv(out_path)
    assert list(sub.columns) == [config.ID_COL, *config.TARGETS]
    assert len(sub) == 7
    validate_submission(sub, expected_rows=7)


def test_predict_csv_reads_only_required_columns(tmp_path, monkeypatch) -> None:
    csv_path = tmp_path / "input.csv"
    pd.DataFrame(
        {
            config.ID_COL: ["a", "b"],
            config.TEXT_COL: ["hello", "world"],
            "source": ["uk_commons", "assemblee"],
            "forbidden_extra": [1, 2],
        }
    ).to_csv(csv_path, index=False)

    seen_usecols: list[list[str]] = []
    real_read_csv = pd.read_csv

    def spy_read_csv(*args, **kwargs):
        seen_usecols.append(list(kwargs["usecols"]))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy_read_csv)
    sub = predict_csv(_DummyEnsemble(), csv_path, nrows=2, chunksize=1)
    assert len(sub) == 2
    assert seen_usecols == [[config.ID_COL, config.TEXT_COL, "source"]]


def test_validate_submission_rejects_invalid() -> None:
    valid = pd.DataFrame(
        {config.ID_COL: ["1", "2"], config.TARGETS[0]: [0.1, 0.9], config.TARGETS[1]: [0.5, 0.5]}
    )
    validate_submission(valid, expected_rows=2)

    bad_nan = valid.copy()
    bad_nan.loc[0, config.TARGETS[0]] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_submission(bad_nan)

    bad_bounds = valid.copy()
    bad_bounds.loc[0, config.TARGETS[1]] = 1.2
    with pytest.raises(ValueError, match="bounds"):
        validate_submission(bad_bounds)

    with pytest.raises(ValueError, match="rows"):
        validate_submission(valid, expected_rows=3)
