# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `scripts/make_submission_package.py`."""
from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "make_submission_package.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("make_submission_package", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_submission_zip_excludes_data_and_caches(tmp_path: Path) -> None:
    mod = _load_module()
    fake_root = tmp_path / "repo"
    (fake_root / "src" / "hparis").mkdir(parents=True)
    (fake_root / "src" / "hparis" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "src" / "hparis" / "__pycache__").mkdir()
    (fake_root / "src" / "hparis" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (fake_root / "tests").mkdir()
    (fake_root / "tests" / "test_ok.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (fake_root / "docs").mkdir()
    (fake_root / "docs" / "RUN_LIVE.md").write_text("# Run\n", encoding="utf-8")
    (fake_root / "data" / "raw").mkdir(parents=True)
    (fake_root / "data" / "raw" / "secret.csv").write_text("id,text\n1,secret\n", encoding="utf-8")
    (fake_root / "models").mkdir()
    (fake_root / "models" / "ensemble_v6.joblib").write_bytes(b"model-bytes")
    (fake_root / "requirements.txt").write_text("pandas>=2.2\n", encoding="utf-8")
    (fake_root / "pyproject.toml").write_text("[project]\nname='hparis'\n", encoding="utf-8")

    out_zip = tmp_path / "dist" / "pkg.zip"
    zip_path, count = mod.build_submission_zip(out_path=out_zip, root=fake_root)

    assert zip_path.exists()
    assert count == 6
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert "src/hparis/__init__.py" in names
    assert "tests/test_ok.py" in names
    assert "docs/RUN_LIVE.md" in names
    assert "models/ensemble_v6.joblib" in names
    assert "requirements.txt" in names
    assert "pyproject.toml" in names
    assert not any(n.startswith("data/") for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
