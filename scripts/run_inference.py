# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Live code assessment: preprocessing + inference of the final v7 model on 10,000 rows.

Usage (from the repository root, with requirements.txt installed and the model in models/):
    python scripts/run_inference.py train.csv
    python scripts/run_inference.py data/raw/x_test_final.csv --out submissions/live.csv

The final model is a single self-contained checkpoint (models/v7_final_s14.joblib): it holds the
v5 ensemble and the v7 mimic (neural teacher + French bridge), so no external resource, network
access or retraining is needed. Preprocessing (sentence splitting, lexicon and embedding features,
bridge inputs) happens inside `model.predict`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # make `hparis` importable without installing the package

from hparis.live_predict import load_model  # noqa: E402

TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]


def main() -> None:
    """Load the checkpoint, read the first 10,000 rows, predict and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="input file (same columns as the contest files)")
    parser.add_argument("--model", default=str(ROOT / "models" / "v7_final_s14.joblib"))
    parser.add_argument("--out", default=str(ROOT / "submissions" / "live.csv"))
    args = parser.parse_args()

    start = time.perf_counter()
    model = load_model(args.model)
    df = pd.read_csv(args.csv, nrows=10000)  # import limited to the first 10,000 lines
    pred = model.predict(df)

    out = pd.DataFrame({"id": df["id"].to_numpy()})
    for target in TARGETS:
        out[target] = pred[target].to_numpy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    elapsed = time.perf_counter() - start
    print(f"{len(out)} rows predicted in {elapsed:.1f} s -> {args.out}")
    print(out[TARGETS].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
