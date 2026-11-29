# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Skip the v6/v7 model tests when their heavier dependencies are not installed.

These modules need LightGBM, SciPy and NLTK (all listed in requirements.txt). A lighter
environment that installs only pandas, numpy and scikit-learn can still run the rest of
the suite instead of failing at collection time.
"""
from __future__ import annotations

import importlib.util

HEAVY_DEPENDENCIES = ("lightgbm", "scipy", "nltk")

# Test files whose imports need the heavy dependencies above.
NEEDS_HEAVY = [
    "test_bridge.py", "test_bridge_v2.py", "test_explain_v6.py", "test_fr_nrc.py", "test_meta.py",
    "test_robustness.py", "test_speed_v6.py", "test_student.py", "test_train_v6.py",
    "test_transfer.py", "test_transfer_sent.py", "test_v7_mimic.py",
]

_missing = [name for name in HEAVY_DEPENDENCIES if importlib.util.find_spec(name) is None]
collect_ignore = NEEDS_HEAVY if _missing else []
