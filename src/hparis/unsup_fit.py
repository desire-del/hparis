# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Fit the unsupervised NRC shrinkage on the train features (no label needed).

    python -m hparis.unsup_fit                      # full train, ~10 columns only
    python -m hparis.unsup_fit --name sample_x_test # quick run on the 10k sample
"""
from __future__ import annotations

import argparse
import json
import time

from hparis import config
from hparis.data import load
from hparis.lexicon import NEEDED_COLS, NRCShrinkage

PARAMS_FILE = config.MODELS_DIR / "nrc_shrinkage.joblib"


def main() -> None:
    """Load the NRC columns, fit the shrinkage and save its parameters."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default=config.TRAIN_FILE, help="dataset name in data/raw")
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--output", default=str(PARAMS_FILE))
    args = p.parse_args()

    start = time.perf_counter()
    df = load(args.name, columns=NEEDED_COLS, nrows=args.nrows)
    model = NRCShrinkage().fit(df)
    config.MODELS_DIR.mkdir(exist_ok=True)
    model.save(args.output)
    print(json.dumps(model.params, indent=2))
    print(f"fitted on {len(df)} rows in {time.perf_counter() - start:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
