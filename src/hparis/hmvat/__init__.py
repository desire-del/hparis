# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT: Hierarchical Multi-View Affect Transformer (docs/HMVAT.md).

Label-free valence / arousal model trained from scratch (random init, no pretrained weights):
a feature Transformer (one token per provided variable), a hierarchical text Transformer
(tiktoken chunks), and a cross-view Transformer with [VAL], [ARO], [CTX] tokens. Torch is
imported only by the modules that need it (`model`, `losses`, `train`, `infer`).
"""
