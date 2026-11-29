# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reproducible v7 blend combining full-model scorers for live evaluation.

Standardises each component model's predictions per axis using fixed reference
moments computed once on unlabelled test predictions, combines them with
per-axis weights, optionally adds a per-language standardised `log_n_words`
term, and rescales to the pooled component mean and spread clipped to [0, 1].

An axis can also be blended language by language (English = uk_commons, us_congress;
French = assemblee, senat): each language then has its own weights, its own reference
moments and its own spread of the weighted sum, so the blend is re-standardised within
each language. The named presets (`s13`, `s14`) fix every constant once, from the
full-test predictions of the component models (unsupervised statistics, no target
information), so any subset of rows (e.g. 10,000 live rows) scores exactly as in a
full run.

    python -m hparis.v7_blend build --out models/v7_blend.joblib
    python -m hparis.v7_blend build --preset s13 --out models/v7_final_s13.joblib
    python -m hparis.v7_blend stats --preset s13 --pred v5=V5.csv --pred v6=V6.csv --pred mimic=M.csv
    python -m hparis.live_predict --model models/v7_final_s13.joblib --nrows 10000
"""
from __future__ import annotations

import argparse
import pprint
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble_text import _language

VALENCE, AROUSAL = config.TARGETS
BLEND_FILE = config.MODELS_DIR / "v7_blend.joblib"
DEFAULT_V5_PATH = config.MODELS_DIR / "ensemble_v5_candidate.joblib"
DEFAULT_V6_PATH = config.MODELS_DIR / "ensemble_v6.joblib"
DEFAULT_MIMIC_PATH = config.MODELS_DIR / "v7_mimic.joblib"
# Mimic used by the final presets: neural teacher with political labels and punctuation.
PRESET_MIMIC_PATH = config.MODELS_DIR / "v7_mimic_polit_punct.joblib"

# Reference moments (mean, std) computed once on the full unlabelled test predictions.
DEFAULT_REF_STATS: dict[str, dict[str, tuple[float, float]]] = {
    VALENCE: {
        "v5": (0.49932080433863757, 0.09134286181487354),
        "v6": (0.49739473279436164, 0.08837437793093358),
        "mimic": (0.49822804649201446, 0.0897176135931574),
    },
    AROUSAL: {
        "v5": (0.5128544615044858, 0.06561790640602495),
        "v6": (0.515640835934326, 0.066196245174217),
        "mimic": (0.5103031755808012, 0.06765819048147693),
    },
}

DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    VALENCE: {"v5": 0.5, "mimic": 0.5},
    AROUSAL: {"v6": 0.5, "mimic": 0.5},
}

# Spread of the weighted z-score sum so the blended score has unit variance before rescaling.
DEFAULT_Z_STD: dict[str, float] = {
    VALENCE: 0.9380398155161283,
    AROUSAL: 0.9228169041363206,
}

# Pooled component mean and std per axis.
DEFAULT_OUTPUT_SCALE: dict[str, tuple[float, float]] = {
    VALENCE: (0.498774425415326, 0.09053023770401547),
    AROUSAL: (0.5129720057575635, 0.06692721782784697),
}

DEFAULT_LENGTH_WEIGHT: dict[str, float] = {
    VALENCE: 0.0,
    AROUSAL: 0.0,
}

# Reference (mean, std) of log_n_words per language on the unlabelled test speeches.
DEFAULT_LENGTH_STATS: dict[str, tuple[float, float]] = {
    "en": (3.9785507728879543, 1.1492628856939584),
    "fr": (3.123571783337704, 1.4010522488459203),
}

# --- Final presets -----------------------------------------------------------------
# Valence weights per language. In English both scorers read the text (1 : 1); in French
# the mimic only reads it through a translation bridge, so the direct ensemble counts twice.
# Rows of any other language (e.g. Italy, which has no `source`) use the pooled 1 : 1 blend.
PRESET_LANG_VALENCE_WEIGHTS: dict[str, dict[str, float]] = {
    "en": {"v5": 1.0, "mimic": 1.0},
    "fr": {"v5": 2.0, "mimic": 1.0},
}
PRESET_POOLED_VALENCE_WEIGHTS: dict[str, float] = {"v5": 1.0, "mimic": 1.0}

PRESETS: dict[str, dict] = {
    # Arousal: mean of the v6 ensemble and the mimic, re-standardised.
    "s13": {
        "weights": {VALENCE: PRESET_POOLED_VALENCE_WEIGHTS, AROUSAL: {"v6": 0.5, "mimic": 0.5}},
        "lang_weights": {VALENCE: PRESET_LANG_VALENCE_WEIGHTS},
        "output_scale": {VALENCE: (0.50, 0.09), AROUSAL: (0.513, 0.067)},
    },
    # Arousal: the mimic alone.
    "s14": {
        "weights": {VALENCE: PRESET_POOLED_VALENCE_WEIGHTS, AROUSAL: {"mimic": 1.0}},
        "lang_weights": {VALENCE: PRESET_LANG_VALENCE_WEIGHTS},
        "output_scale": {VALENCE: (0.50, 0.09), AROUSAL: (0.513, 0.067)},
    },
}

# Moments (mean, sample std) of the component predictions on the 372,812 unlabelled test
# speeches, and the sample std of each weighted z-score sum on the same rows. Produced by
# `python -m hparis.v7_blend stats --preset ...` and copied here once.
_VALENCE_REF = {
    "v5": (0.49932080433863757, 0.09134286181487354),
    "mimic": (0.4971421370201773, 0.08594414735703883),
}
_VALENCE_LANG_REF = {
    "en": {"v5": (0.5017791314640407, 0.08079813957624486),
           "mimic": (0.4944628461910572, 0.09093478854035515)},
    "fr": {"v5": (0.49686247721323445, 0.10073060806374447),
           "mimic": (0.49982142784929734, 0.08055643681785907)},
}
_VALENCE_LANG_Z_STD = {"en": 1.8564742644533825, "fr": 2.7867307747483303}
_VALENCE_POOLED_Z_STD = 1.841182792849832
_MIMIC_AROUSAL_REF = (0.5210361317119463, 0.07101622146437751)

PRESET_STATS: dict[str, dict] = {
    "s13": {
        "ref_stats": {VALENCE: _VALENCE_REF,
                      AROUSAL: {"v6": (0.515640835934326, 0.066196245174217),
                                "mimic": _MIMIC_AROUSAL_REF}},
        "z_std": {VALENCE: _VALENCE_POOLED_Z_STD, AROUSAL: 0.9125290588029339},
        "lang_ref_stats": {VALENCE: _VALENCE_LANG_REF},
        "lang_z_std": {VALENCE: _VALENCE_LANG_Z_STD},
    },
    "s14": {
        "ref_stats": {VALENCE: _VALENCE_REF, AROUSAL: {"mimic": _MIMIC_AROUSAL_REF}},
        "z_std": {VALENCE: _VALENCE_POOLED_Z_STD, AROUSAL: 1.0},
        "lang_ref_stats": {VALENCE: _VALENCE_LANG_REF},
        "lang_z_std": {VALENCE: _VALENCE_LANG_Z_STD},
    },
}


@dataclass
class V7Blend:
    """Standardise-and-blend wrapper over full-model scorers.

    Attributes:
        models: Mapping from component name to a fitted scorer exposing
            `required_columns()` and `predict(df)`.
        weights: Per-target mapping `{component_name: weight}`.
        ref_stats: Per-target mapping `{component_name: (mean, std)}` used to
            standardise each component's raw prediction.
        output_scale: Per-target `(mean, std)` applied after blending.
        z_std: Per-target reference standard deviation of the weighted z-score sum.
        length_weight: Optional per-target weight for per-language standardised
            `log_n_words` (zero by default).
        length_stats: Per-language `(mean, std)` for `log_n_words`.
        lang_weights: Optional per-target mapping `{language: {component_name: weight}}`.
            For a target listed here, the rows of each listed language are blended with
            that language's weights, moments and spread; rows of any other language
            fall back to `weights`, `ref_stats` and `z_std`. Empty by default, which
            keeps the pooled behaviour.
        lang_ref_stats: Per-target `{language: {component_name: (mean, std)}}`.
        lang_z_std: Per-target `{language: std of the weighted z-score sum}`.
    """

    models: dict[str, object] = field(default_factory=dict)
    weights: dict[str, dict[str, float]] = field(default_factory=dict)
    ref_stats: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    output_scale: dict[str, tuple[float, float]] = field(default_factory=dict)
    z_std: dict[str, float] = field(default_factory=dict)
    length_weight: dict[str, float] = field(default_factory=dict)
    length_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    lang_weights: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    lang_ref_stats: dict[str, dict[str, dict[str, tuple[float, float]]]] = field(
        default_factory=dict
    )
    lang_z_std: dict[str, dict[str, float]] = field(default_factory=dict)

    def __setstate__(self, state: dict) -> None:
        """Restore pickles saved before the per-language fields existed."""
        self.__dict__.update(state)
        for name in ("lang_weights", "lang_ref_stats", "lang_z_std"):
            self.__dict__.setdefault(name, {})

    def active_models(self) -> list[str]:
        """Return component names with a non-zero weight on at least one axis."""
        seen: list[str] = []
        for target in config.TARGETS:
            groups = [self.weights.get(target, {}), *self.lang_weights.get(target, {}).values()]
            for comp_weights in groups:
                for name, weight in comp_weights.items():
                    if weight != 0.0 and name not in seen:
                        seen.append(name)
        return seen

    def _uses_length(self) -> bool:
        """Whether any target axis has a non-zero `log_n_words` adjustment."""
        return any(self.length_weight.get(t, 0.0) != 0.0 for t in config.TARGETS)

    def _uses_language(self) -> bool:
        """Whether any target axis is blended language by language."""
        return any(self.lang_weights.get(t) for t in config.TARGETS)

    def required_columns(self) -> list[str]:
        """Union of required input columns across all active component models."""
        cols: list[str] = []
        for name in self.active_models():
            cols += self.models[name].required_columns()
        if self._uses_language():
            cols.append("source")
        if self._uses_length():
            cols += ["source", "log_n_words"]
        return list(dict.fromkeys(cols))

    def _standardized_length(self, df: pd.DataFrame) -> np.ndarray:
        """Compute `log_n_words` standardised within each language."""
        if "log_n_words" not in df.columns:
            raise KeyError("`log_n_words` column is required when `length_weight` is non-zero")
        lang = _language(df).to_numpy()
        raw = pd.to_numeric(df["log_n_words"], errors="coerce").to_numpy(dtype=float)
        z_len = np.zeros(len(df), dtype=float)
        for code, (mean, sd) in self.length_stats.items():
            if sd > 0.0:
                mask = (lang == code) & np.isfinite(raw)
                z_len[mask] = (raw[mask] - mean) / sd
        return z_len

    @staticmethod
    def _weighted_z(
        raw: dict[str, np.ndarray],
        comp_weights: dict[str, float],
        stats: dict[str, tuple[float, float]],
        scale_z: float,
        label: str,
    ) -> np.ndarray:
        """Weighted sum of fixed-moment z-scores, divided by its reference spread."""
        z_sum = np.zeros(len(next(iter(raw.values()))), dtype=float)
        for name, weight in comp_weights.items():
            if weight == 0.0:
                continue
            mean, sd = stats[name]
            if sd <= 0.0:
                raise ValueError(f"Non-positive reference std for {name}/{label}: {sd}")
            z_sum += weight * ((raw[name] - mean) / sd)
        return z_sum / scale_z if scale_z > 0.0 else z_sum

    def _blend_target(
        self, preds: dict[str, pd.DataFrame], target: str, lang: np.ndarray | None
    ) -> np.ndarray:
        """Standardised blend for one axis, language by language when configured."""
        raw = {name: p[target].to_numpy(dtype=float) for name, p in preds.items()}
        by_lang = self.lang_weights.get(target, {})
        if not by_lang:
            return self._weighted_z(raw, self.weights.get(target, {}),
                                    self.ref_stats.get(target, {}),
                                    self.z_std.get(target, 1.0), target)

        z_blend = np.full(len(lang), np.nan)
        rest = np.ones(len(lang), dtype=bool)
        for code, comp_weights in by_lang.items():
            mask = lang == code
            rest &= ~mask
            if mask.any():
                sub = {name: values[mask] for name, values in raw.items()}
                z_blend[mask] = self._weighted_z(
                    sub, comp_weights, self.lang_ref_stats[target][code],
                    self.lang_z_std[target][code], f"{target}/{code}")
        if rest.any():
            if not self.weights.get(target):
                raise ValueError(f"No pooled weights for {target} rows outside {list(by_lang)}")
            sub = {name: values[rest] for name, values in raw.items()}
            z_blend[rest] = self._weighted_z(sub, self.weights[target],
                                             self.ref_stats.get(target, {}),
                                             self.z_std.get(target, 1.0), target)
        return z_blend

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict blended `[0, 1]` valence and arousal scores for `df`.

        All moments are stored constants, so a row's score never depends on the other
        rows it is predicted with: chunked or partial runs match the full run exactly.
        """
        active = self.active_models()
        if not active:
            raise ValueError("V7Blend has no active component models")
        preds = {name: self.models[name].predict(df) for name in active}
        z_len = self._standardized_length(df) if self._uses_length() else None
        lang = _language(df).to_numpy() if self._uses_language() else None

        out: dict[str, np.ndarray] = {}
        for target in config.TARGETS:
            z_blend = self._blend_target(preds, target, lang)
            lw = self.length_weight.get(target, 0.0)
            if z_len is not None and lw != 0.0:
                z_blend = z_blend + lw * z_len

            out_mean, out_sd = self.output_scale.get(target, (0.5, 0.1))
            out[target] = np.clip(out_mean + out_sd * z_blend, 0.0, 1.0)

        return pd.DataFrame(out, index=df.index, columns=config.TARGETS)

    def save(self, path: Path = BLEND_FILE) -> Path:
        """Serialise the blend to `path` with joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = BLEND_FILE) -> V7Blend:
        """Load a serialised `V7Blend` from `path`."""
        return joblib.load(path)


def build_default_blend(
    v5_path: Path = DEFAULT_V5_PATH,
    v6_path: Path = DEFAULT_V6_PATH,
    mimic_path: Path = DEFAULT_MIMIC_PATH,
) -> V7Blend:
    """Assemble the default `V7Blend` from saved v5, v6 and v7 mimic artefacts."""
    models = {
        "v5": joblib.load(v5_path),
        "v6": joblib.load(v6_path),
        "mimic": joblib.load(mimic_path),
    }
    return V7Blend(
        models=models,
        weights={k: dict(v) for k, v in DEFAULT_WEIGHTS.items()},
        ref_stats={k: dict(v) for k, v in DEFAULT_REF_STATS.items()},
        output_scale=dict(DEFAULT_OUTPUT_SCALE),
        z_std=dict(DEFAULT_Z_STD),
        length_weight=dict(DEFAULT_LENGTH_WEIGHT),
        length_stats=dict(DEFAULT_LENGTH_STATS),
    )


def preset_blend(preset: str, models: dict[str, object], stats: dict | None = None) -> V7Blend:
    """`V7Blend` for a named preset, with its stored statistics unless `stats` is given.

    Args:
        preset: Key of `PRESETS`.
        models: Component scorers by name; only the components the preset uses are kept.
        stats: Optional output of `reference_statistics` (defaults to `PRESET_STATS`).
    """
    spec = PRESETS[preset]
    stats = PRESET_STATS[preset] if stats is None else stats
    blend = V7Blend(
        models={},
        weights={t: dict(w) for t, w in spec["weights"].items()},
        ref_stats={t: dict(s) for t, s in stats["ref_stats"].items()},
        output_scale=dict(spec["output_scale"]),
        z_std=dict(stats["z_std"]),
        lang_weights={t: {g: dict(w) for g, w in by.items()}
                      for t, by in spec["lang_weights"].items()},
        lang_ref_stats={t: {g: dict(s) for g, s in by.items()}
                        for t, by in stats["lang_ref_stats"].items()},
        lang_z_std={t: dict(by) for t, by in stats["lang_z_std"].items()},
    )
    blend.models = {name: models[name] for name in blend.active_models()}
    return blend


def build_preset_blend(
    preset: str,
    v5_path: Path = DEFAULT_V5_PATH,
    v6_path: Path = DEFAULT_V6_PATH,
    mimic_path: Path = PRESET_MIMIC_PATH,
) -> V7Blend:
    """Load the component artefacts a preset needs and return its `V7Blend`."""
    paths = {"v5": v5_path, "v6": v6_path, "mimic": mimic_path}
    needed = preset_blend(preset, {name: None for name in paths}).active_models()
    return preset_blend(preset, {name: joblib.load(paths[name]) for name in needed})


def reference_statistics(
    preset: str, preds: dict[str, pd.DataFrame], language: pd.Series
) -> dict:
    """Moments a preset needs, from unlabelled component predictions (sample std, ddof=1).

    Args:
        preset: Key of `PRESETS`.
        preds: Component predictions by name, each with the two target columns and
            aligned on the same rows.
        language: Language code per row ('en', 'fr', ...), aligned with `preds`.

    Returns:
        Dict with `ref_stats`, `z_std`, `lang_ref_stats` and `lang_z_std`, in the
        layout of `PRESET_STATS`.
    """
    spec = PRESETS[preset]
    lang = np.asarray(language)

    def moments(weights: dict[str, float], target: str, mask: np.ndarray):
        stats, z_sum = {}, 0.0
        for name, weight in weights.items():
            x = preds[name][target].to_numpy(dtype=float)[mask]
            stats[name] = (float(x.mean()), float(x.std(ddof=1)))
            z_sum = z_sum + weight * (x - stats[name][0]) / stats[name][1]
        return stats, float(np.std(z_sum, ddof=1))

    out: dict = {"ref_stats": {}, "z_std": {}, "lang_ref_stats": {}, "lang_z_std": {}}
    everyone = np.ones(len(lang), dtype=bool)
    for target, weights in spec["weights"].items():
        out["ref_stats"][target], out["z_std"][target] = moments(weights, target, everyone)
    for target, by_lang in spec["lang_weights"].items():
        out["lang_ref_stats"][target], out["lang_z_std"][target] = {}, {}
        for code, weights in by_lang.items():
            stats, z_sd = moments(weights, target, lang == code)
            out["lang_ref_stats"][target][code] = stats
            out["lang_z_std"][target][code] = z_sd
    return out


def _read_sources(path: Path) -> pd.Series:
    """Parliament of each speech, indexed by id (two columns read in chunks)."""
    parts = pd.read_csv(path, usecols=[config.ID_COL, "source"], chunksize=50_000)
    return pd.concat(parts).set_index(config.ID_COL)["source"]


def main(argv: list[str] | None = None) -> None:
    """CLI: `build` a serialised `V7Blend`, or print a preset's reference `stats`."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    build_p = sub.add_parser("build")
    build_p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                         help="final preset (default: the original pooled blend)")
    build_p.add_argument("--v5", type=Path, default=DEFAULT_V5_PATH)
    build_p.add_argument("--v6", type=Path, default=DEFAULT_V6_PATH)
    build_p.add_argument("--mimic", type=Path, default=None,
                         help=f"mimic artefact (default: {DEFAULT_MIMIC_PATH.name}, "
                              f"or {PRESET_MIMIC_PATH.name} with --preset)")
    build_p.add_argument("--out", type=Path, default=BLEND_FILE)
    stats_p = sub.add_parser("stats")
    stats_p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    stats_p.add_argument("--pred", action="append", required=True, metavar="NAME=CSV",
                         help="full-test predictions of one component (id + targets)")
    stats_p.add_argument("--input", type=Path,
                         default=config.DATA_RAW / f"{config.TEST_FILE}.csv")
    args = p.parse_args(argv)

    if args.cmd == "build":
        if args.preset is None:
            blend = build_default_blend(v5_path=args.v5, v6_path=args.v6,
                                        mimic_path=args.mimic or DEFAULT_MIMIC_PATH)
        else:
            blend = build_preset_blend(args.preset, v5_path=args.v5, v6_path=args.v6,
                                       mimic_path=args.mimic or PRESET_MIMIC_PATH)
        out_path = blend.save(args.out)
        print(f"saved -> {out_path} (cols={len(blend.required_columns())}, active={blend.active_models()})")
    elif args.cmd == "stats":
        preds = {}
        for item in args.pred:
            name, path = item.split("=", 1)
            preds[name] = pd.read_csv(path).set_index(config.ID_COL)
        ids = next(iter(preds.values())).index
        preds = {name: df.loc[ids] for name, df in preds.items()}
        source = _read_sources(args.input).loc[ids].to_frame()
        pprint.pprint(reference_statistics(args.preset, preds, _language(source)), width=100)


if __name__ == "__main__":
    # Run through the package so the pickled class is hparis.v7_blend.V7Blend.
    from hparis.v7_blend import main as package_main

    package_main()
