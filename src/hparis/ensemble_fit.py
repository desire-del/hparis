# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Fit the final ensemble on a stratified sample of train speeches (no label needed).

Kept apart from ensemble.py so the pickled class is hparis.ensemble.EnsembleScorer
(running ensemble.py as a script would pickle it as __main__.EnsembleScorer).

    python -m hparis.ensemble_fit                  # 10,000 speeches per parliament
    python -m hparis.ensemble_fit --per-source 2000
"""
from __future__ import annotations

import argparse
import time

from hparis import config
from hparis.ensemble import AXIS_NAMES, ENSEMBLE_FILE, build_default, sample_train


def main() -> None:
    """Sample train speeches, fit the ensemble, save it and print its statistics."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-source", type=int, default=10_000)
    args = p.parse_args()

    start = time.perf_counter()
    df = sample_train(args.per_source)
    model = build_default().fit(df)
    config.MODELS_DIR.mkdir(exist_ok=True)
    model.save()
    for name, stats in model.stats.items():
        print(name, {AXIS_NAMES.get(t, t): tuple(round(v, 3) for v in ms)
                     for t, ms in stats.items()})
    print(f"fitted on {len(df)} speeches in {time.perf_counter() - start:.1f}s -> {ENSEMBLE_FILE}")


if __name__ == "__main__":
    main()
