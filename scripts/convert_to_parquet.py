# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""One-off: convert big raw CSVs to parquet (5-10x faster to load, smaller on disk)."""
import pandas as pd

from hparis import config

for name in [config.TRAIN_FILE, config.TEST_FILE, config.ITALIA_FILE]:
    src = config.DATA_RAW / f"{name}.csv"
    dst = config.DATA_PROCESSED / f"{name}.parquet"
    if dst.exists():
        print(f"skip {dst.name}")
        continue
    print(f"{src.name} -> {dst.name} ...")
    pd.read_csv(src).to_parquet(dst, index=False)
print("done")
