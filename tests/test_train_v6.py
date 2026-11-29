# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.train_v6`."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hparis import config, train_v6
from hparis.ensemble_text import AXIS_NAMES


def test_check_external_resources_missing_raises(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing_emobank.csv"
    specs = [("emobank", missing_file, "1.0", "https://github.com/JULIELab/EmoBank")]
    with pytest.raises(FileNotFoundError, match="github.com/JULIELab/EmoBank"):
        train_v6.check_external_resources(specs)


def test_check_external_resources_present(tmp_path: Path) -> None:
    f = tmp_path / "lex.txt"
    f.write_text("ok", encoding="utf-8")
    specs = [("nrc_vad", f, "v2.1", "https://saifmohammad.com/WebPages/nrc-vad.html")]
    out = train_v6.check_external_resources(specs)
    assert out == {"nrc_vad": {"version": "v2.1", "path": str(f)}}


def test_train_v6_pipeline_order_and_manifest(tmp_path: Path, monkeypatch) -> None:
    order: list[str] = []
    out_model = tmp_path / "sub" / "ensemble.joblib"

    monkeypatch.setattr(
        train_v6, "check_external_resources",
        lambda specs=None: {"emobank": {"version": "1.0", "path": "x"}},
    )
    monkeypatch.setattr(
        train_v6.emobank, "load_emobank",
        lambda: pd.DataFrame({
            "split": ["train", "dev", "test"],
            "text": ["good day", "bad day", "calm day"],
            "V": [4.0, 2.0, 3.0],
            "A": [3.5, 3.0, 2.5],
        }),
    )
    monkeypatch.setattr(
        train_v6.emobank, "tune_and_evaluate",
        lambda df: (order.append("emobank") or {"dummy": True}, {"alpha": 1.0}),
    )
    monkeypatch.setattr(train_v6, "load_nrc_vad", lambda version=None: {"good": (0.8, 0.5, 0.5)})
    monkeypatch.setattr(
        train_v6.benchmarks, "load_parlasent",
        lambda: pd.DataFrame({
            "sentence": ["we support this", "we oppose this"],
            "valence_ord": [2, 0],
            "valence_6": [4.0, 1.0],
            "document_id": ["d1", "d2"],
        }),
    )
    monkeypatch.setattr(
        train_v6.transfer_fit, "extract_transfer_features",
        lambda texts, vad: pd.DataFrame({"f1": np.zeros(len(texts))}),
    )

    class _DummyTransfer:
        def __init__(self, **kwargs):
            pass

        def save(self, path: Path) -> None:
            Path(path).write_bytes(b"tr")

    monkeypatch.setattr(train_v6, "TransferScorer", _DummyTransfer)
    monkeypatch.setattr(
        train_v6.transfer_fit, "fit_transfer_multiscale",
        lambda scorer, *a, **kw: order.append("transfer_fit") or scorer,
    )
    monkeypatch.setattr(
        train_v6.meta_fit, "build_human_oof_dataset",
        lambda **kw: order.append("meta_fit") or {},
    )

    class _DummyMeta:
        def save(self, path: Path) -> None:
            Path(path).write_bytes(b"meta")

    monkeypatch.setattr(
        train_v6.meta_fit, "_fit_fold_meta",
        lambda *a, **kw: (_DummyMeta(), {}),
    )

    class _DummyEnsemble:
        bridge_other = False
        bridge = SimpleNamespace(fidelity={config.TARGETS[0]: 0.91, config.TARGETS[1]: 0.74})

        def required_columns(self) -> list[str]:
            return ["id", "clean_text", "source"]

        def fit(self, df: pd.DataFrame) -> None:
            order.append("ensemble_fit")

        def fit_bridge(self, *a, **kw) -> None:
            order.append("bridge_fit")

        def save(self, path: Path) -> None:
            Path(path).write_bytes(b"ens")

    monkeypatch.setattr(train_v6.ensemble_build, "build_default", lambda **kw: _DummyEnsemble())
    raw_csv = tmp_path / "sample_x_test.csv"
    pd.DataFrame({
        "id": [1, 2],
        "clean_text": ["hello", "bonjour"],
        "source": ["uk_commons", "assemblee"],
        "date": ["2020-01-01", "2020-01-02"],
    }).to_csv(raw_csv, index=False)
    monkeypatch.setattr(train_v6.config, "DATA_RAW", tmp_path)
    monkeypatch.setattr(train_v6, "bridge_columns", lambda h: [])
    monkeypatch.setattr(train_v6, "valence_bridge_columns", lambda h: [])
    monkeypatch.setattr(train_v6, "arousal_bridge_columns", lambda h: [])

    manifest = train_v6.train_v6_pipeline(out_path=out_model, quick=True, seed=123)
    assert order == ["emobank", "transfer_fit", "meta_fit", "ensemble_fit", "bridge_fit"]
    assert out_model.exists()
    manifest_file = out_model.parent / "MANIFEST.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["seed"] == 123
    assert loaded["quick"] is True
    assert loaded["bridge_fidelity"] == {AXIS_NAMES[config.TARGETS[0]]: 0.91, AXIS_NAMES[config.TARGETS[1]]: 0.74}
    assert set(loaded["step_durations_s"]) == {"emobank", "transfer_fit", "meta_fit", "ensemble_fit"}
    assert loaded["total_duration_s"] >= 0.0
    assert manifest["seed"] == 123
