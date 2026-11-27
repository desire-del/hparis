# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Guard-rails for the contest rules (docs/Reglement_Hickathon2026.pdf, Art. 7 ter and 10)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_DIRS = ["src", "scripts", "tests"]

# Art. 7 ter: AutoML is forbidden (list may be extended by the organisers at kickoff).
FORBIDDEN_PACKAGES = {"autogluon", "h2o", "auto-sklearn", "autosklearn", "flaml", "tpot"}


def _requirement_names() -> set[str]:
    names = set()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.add(re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower())
    return names


def test_no_automl_in_requirements():
    found = {n for n in _requirement_names() if n.split(".")[0] in FORBIDDEN_PACKAGES}
    assert not found, f"AutoML is forbidden by the contest rules (Art. 7 ter): {found}"


def test_python_files_have_contest_header():
    missing = [
        str(p.relative_to(ROOT))
        for d in PY_DIRS
        for p in (ROOT / d).rglob("*.py")
        if "HI!CKATHON" not in "".join(p.read_text(encoding="utf-8").splitlines(True)[:6])
    ]
    assert not missing, f"Add the HI!CKATHON header (see CONTRIBUTING.md) to: {missing}"
