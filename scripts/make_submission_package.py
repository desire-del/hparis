# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Build the self-contained submission archive `dist/hparis_v6_submission.zip`.

Packages source code, tests, dependencies, execution guide (`docs/RUN_LIVE.md`),
project documentation, and `models/ensemble_v6.joblib` while strictly excluding
`data/` and temporary/cache artifacts.

    python scripts/make_submission_package.py
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "dist" / "hparis_v6_submission.zip"
DEFAULT_MODEL = Path("models/ensemble_v6.joblib")

ROOT_FILES = (
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "COPYING",
    "COPYING.LESSER",
)

USEFUL_DOCS = (
    "docs/RUN_LIVE.md",
    "docs/LIVE_EVAL.md",
    "docs/METHOD_V6.md",
    "docs/EXPLAIN_V6.md",
    "docs/ROBUSTNESS_V6.md",
    "docs/SUBMISSION_CHECKLIST.md",
    "docs/DATA_AUDIT.md",
    "docs/PREPROCESSING.md",
    "docs/AROUSAL_RESOURCES.md",
    "docs/TEXT_MODEL.md",
    "docs/SPEED_V6.md",
    "docs/CLEAN_CLONE.md",
)


def _is_ignored(rel_path: Path) -> bool:
    """Return True if a relative path should never enter the submission zip."""
    parts = set(rel_path.parts)
    if parts & {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", "data", "dist"}:
        return True
    return rel_path.suffix in {".pyc", ".pyo"}


def collect_package_files(
    root: Path = ROOT,
    model_rel: Path = DEFAULT_MODEL,
) -> list[tuple[Path, str]]:
    """Collect `(abs_path, arcname)` pairs to write into the submission zip."""
    items: list[tuple[Path, str]] = []
    seen_arcnames: set[str] = set()

    def _add(abs_path: Path, rel: Path) -> None:
        if _is_ignored(rel):
            return
        arcname = rel.as_posix()
        if arcname not in seen_arcnames:
            seen_arcnames.add(arcname)
            items.append((abs_path, arcname))

    for directory in ("src", "tests"):
        base = root / directory
        if not base.is_dir():
            raise FileNotFoundError(f"Required directory missing: {base}")
        for path in sorted(base.rglob("*")):
            if path.is_file():
                _add(path, path.relative_to(root))

    for name in ROOT_FILES:
        path = root / name
        if path.is_file():
            _add(path, Path(name))

    for doc_rel in USEFUL_DOCS:
        path = root / doc_rel
        if path.is_file():
            _add(path, Path(doc_rel))

    model_abs = root / model_rel
    if not model_abs.is_file():
        raise FileNotFoundError(f"Model file not found: {model_abs}")
    _add(model_abs, model_rel)

    return items


def build_submission_zip(
    out_path: Path = DEFAULT_OUT,
    root: Path = ROOT,
    model_rel: Path = DEFAULT_MODEL,
) -> tuple[Path, int]:
    """Create the submission zip archive and return `(out_path, file_count)`."""
    items = collect_package_files(root=root, model_rel=model_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for abs_path, arcname in items:
            zf.write(abs_path, arcname=arcname)
    return out_path, len(items)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for building `dist/hparis_v6_submission.zip`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    zip_path, count = build_submission_zip(out_path=args.out, root=ROOT, model_rel=args.model)
    size_mb = zip_path.stat().st_size / 1_000_000
    print(f"Created {zip_path} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
