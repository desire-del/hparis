# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT configuration: dataclasses, TOML file (configs/hmvat.toml) and ablation variants.

Variants (docs/HMVAT.md section 6):
  T1  feature Transformer + masked feature modelling; score = MFM imputation of the teachers
  T2  T1 + cross-view prediction (factor decoder on [VAL]/[ARO])
  T3  T2 + confidence-weighted pairwise ranking + variance regularisation
  T4  T3 + hierarchical text Transformer (tiktoken chunks, MIL pooling)
  T5  T4 + masked language modelling + consistency learning
  T6  ensemble of seeds of a variant + calibration (`scripts/hmvat.py ensemble`)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import tomllib

from hparis import config as pconfig

CONFIG_FILE = pconfig.ROOT / "configs" / "hmvat.toml"
CACHE_DIR = pconfig.DATA_PROCESSED / "hmvat"
RUNS_DIR = pconfig.MODELS_DIR / "hmvat"
REPORTS_DIR = pconfig.ROOT / "reports" / "hmvat"


@dataclass
class ModelCfg:
    d: int = 128
    heads: int = 4
    ff: int = 256
    dropout: float = 0.1
    feat_layers: int = 3
    text_layers: int = 3
    chunk_layers: int = 1          # discourse-level contextualisation of the chunk vectors
    xview_layers: int = 2
    glove_tokens: int = 4          # 0 = one token per GloVe dimension
    pooling: str = "weighted"      # mean | weighted (token count) | attention
    nuisance: list[str] = field(default_factory=lambda: ["coverage"])  # + length, source


@dataclass
class TextCfg:
    enabled: bool = False
    backend: str = "tiktoken"      # tiktoken | words (corpus word vocabulary, rules fallback)
    encoding: str = "cl100k_base"
    chunk_len: int = 128
    min_count: int = 3             # compact vocabulary: train tokens seen >= min_count times
    mlm_prob: float = 0.15
    aug_mask_prob: float = 0.10    # consistency view: [MASK] only, negations protected


@dataclass
class LossCfg:
    mfm: float = 1.0
    mlm: float = 1.0
    xview: float = 2.0
    rank: float = 0.5
    cons: float = 0.1
    var: float = 0.1
    balance: str = "ema"           # none | ema (divide each loss by its running magnitude)
    mfm_ratio: float = 0.30
    group_mask_prob: float = 0.5   # share of samples where a whole feature group is masked
    huber_delta: float = 1.0
    pref_temperature: float = 1.0
    pref_min_conf: float = 0.05
    pref_min_sources: int = 1      # decisive sources required (2 = both LC and R)
    max_pairs: int = 4096
    var_gamma: float = 1.0
    feat_dropout: float = 0.10     # consistency augmentations
    view_dropout: float = 0.10
    feat_view_dropout: float = 0.30  # consistency pass sees the text only (EmoBank test path)


@dataclass
class TrainCfg:
    lr: float = 3e-4
    wd: float = 1e-2
    clip: float = 1.0
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.1
    batch: int = 256
    accum: int = 1
    steps_ssl: int = 1500
    steps_xview: int = 1500
    steps_affect: int = 3000
    amp: str = "auto"              # auto | bf16 | fp16 | none
    device: str = "cpu"            # personal GPUs are forbidden (Art. 7 ter): opt-in only
    threads: int = 0               # 0 = torch default
    num_workers: int = 2
    seed: int = 42
    train_sample: int = 0          # 0 = all training speeches
    init_from: str = ""            # checkpoint to warm-start from (phases to rerun via steps)
    val_sample: int = 20000
    log_every: int = 50
    eval_every: int = 500
    ckpt_every: int = 1000
    length_buckets: int = 4        # parliament x length quartile: pairs still span lengths


@dataclass
class HMVATCfg:
    variant: str = "T3"
    objectives: list[str] = field(default_factory=lambda: ["mfm", "xview", "rank", "var"])
    score: str = "heads"           # heads | mfm_impute (T1)
    model: ModelCfg = field(default_factory=ModelCfg)
    text: TextCfg = field(default_factory=TextCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict:
        return asdict(self)


VARIANTS: dict[str, dict] = {
    "T1": {"objectives": ["mfm"], "score": "mfm_impute",
           "train": {"steps_xview": 0, "steps_affect": 0}},
    "T2": {"objectives": ["mfm", "xview"], "train": {"steps_affect": 0}},
    "T3": {"objectives": ["mfm", "xview", "rank", "var"]},
    "T4": {"objectives": ["mfm", "xview", "rank", "var"], "text": {"enabled": True}},
    "T5": {"objectives": ["mfm", "mlm", "xview", "rank", "var", "cons"],
           "text": {"enabled": True}},
}


def _merge(obj, upd: dict):
    for k, v in upd.items():
        cur = getattr(obj, k)
        if is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            setattr(obj, k, copy.deepcopy(v))
    return obj


def _parse_override(s: str) -> dict:
    """'train.batch=128' -> {'train': {'batch': 128}} (value parsed as TOML)."""
    key, val = s.split("=", 1)
    try:   # TOML literal (numbers, booleans, lists, quoted strings) ...
        parsed = tomllib.loads(f"v = {val}")["v"] if val else ""
    except tomllib.TOMLDecodeError:   # ... else the raw string (e.g. a path)
        parsed = val
    out: dict = {}
    cur = out
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = parsed
    return out


def load_config(variant: str = "T3", path: Path | None = CONFIG_FILE,
                overrides: list[str] | None = None) -> HMVATCfg:
    """Defaults < [base] tables of the TOML < variant preset < [variants.<id>] < overrides."""
    cfg = HMVATCfg(variant=variant)
    data = tomllib.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    base = {k: v for k, v in data.items() if k != "variants"}
    _merge(cfg, base)
    if variant not in VARIANTS and variant not in data.get("variants", {}):
        raise ValueError(f"unknown variant {variant}; known: {sorted(VARIANTS)}")
    _merge(cfg, VARIANTS.get(variant, {}))
    _merge(cfg, data.get("variants", {}).get(variant, {}))
    for o in overrides or []:
        _merge(cfg, _parse_override(o))
    cfg.variant = variant
    return cfg


def from_dict(d: dict) -> HMVATCfg:
    cfg = HMVATCfg()
    names = {f.name for f in fields(HMVATCfg)}
    return _merge(cfg, {k: v for k, v in d.items() if k in names})
