# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Shared paths and constants. Change things here, not in each script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"

TRAIN_FILE = "x_train_final"
TEST_FILE = "x_test_final"
ITALIA_FILE = "x_Italia"
# Outputs of `make preprocess` (data/processed/, gitignored): load them with hparis.data.load.
TRAIN_PREP, TEST_PREP, ITALIA_PREP = (f"{f}_prep" for f in (TRAIN_FILE, TEST_FILE, ITALIA_FILE))
SUBMISSION_TEMPLATE = DATA_RAW / "y_test_zero.csv"
# TODO(team): the train targets are NOT in the official package (both zip parts checked on
# 27/11). Get them from HFactory / the organisers, then set the real file name here.
Y_TRAIN_FILE = DATA_RAW / "y_train.csv"

ID_COL = "id"
TEXT_COL = "clean_text"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
NON_FEATURE_COLS = [ID_COL, TEXT_COL, "date", "source"]

SEED = 42
N_FOLDS = 5
