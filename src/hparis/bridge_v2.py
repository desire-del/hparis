# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Bridge v2: language-comparable inputs and a LightGBM (+ MLP) regressor of the teacher.

The v7 bridge learns the raw English teacher score from provided columns on English
speeches and is then applied to French speeches. A column only transfers if its values
mean the same thing in both languages. The `nrc_*`, `glove_mean_*`, `en_*` and `ctx_*`
columns are computed on the organisers' English translation of every speech, so they are
comparable by construction; `native_*` columns are measured on the source-language text
(accents, word lengths, punctuation habits) and may simply encode the language.

1. Adversarial validation per column (`adversarial_auc`): AUC of separating English from
   French speeches with that single column. A column with AUC > 0.70 is flagged as
   non-comparable across languages.
2. Inputs (`v2_bridge_columns`): all translation-derived columns (NRC V/A/D for both
   targets, coverage indicators, GloVe means, `en_*`, `ctx_*`) plus only the `native_*`
   columns that pass the adversarial check. Reaction cues are never used.
3. Regressor (`BridgeV2`): LightGBM, optionally averaged with a standardised two-layer
   `MLPRegressor` with early stopping; out-of-fold fidelity is measured with GroupKFold by
   sitting. The output stays on the teacher's raw scale.

    python -m hparis.bridge_v2 sample   # English sample scored by the neural teacher (cache)
    python -m hparis.bridge_v2 audit    # adversarial AUC + fidelity (old v7 cols, v2, v2+MLP)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hparis import config
from hparis.bridge import (
    LGB_PARAMS_BY_TARGET,
    FrenchBridge,
    arousal_bridge_columns,
    valence_bridge_columns,
)
from hparis.columns import DUPLICATE_COLS, GLOVE_PREFIX, REACTION_COLS
from hparis.ensemble_text import ENGLISH, FRENCH
from hparis.groups import group_folds

ADV_THRESHOLD = 0.70
TRANSLATION_PREFIXES = ("nrc_", GLOVE_PREFIX, "en_", "ctx_")
NATIVE_PREFIX = "native_"
CACHE_FILE = config.DATA_PROCESSED / "bridge2_sample.joblib"
MLP_HIDDEN = (128, 64)
# Named BridgeV2 settings; "default" is the original bridge. "tuned": 3-fold search on the
# cached English sample (sitting groups) — more, faster-learning trees on fewer columns per
# tree raise the arousal LightGBM fidelity; valence keeps its parameters.
PRESETS: dict[str, dict] = {
    "default": {},
    "tuned": {"lgbm_params": {config.TARGETS[1]: {"learning_rate": 0.05, "n_estimators": 2000,
                                                  "colsample_bytree": 0.5}}},
}


def candidate_columns(header: list[str]) -> list[str]:
    """All columns the bridge may consider: translation-derived and native, no reaction cues."""
    banned = set(REACTION_COLS) | set(DUPLICATE_COLS)
    return [c for c in header
            if c.startswith((*TRANSLATION_PREFIXES, NATIVE_PREFIX)) and c not in banned]


def adversarial_auc(df_en: pd.DataFrame, df_fr: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Single-column AUC of telling English from French speeches, folded to [0.5, 1].

    A rank-based AUC of one column is the best any monotone classifier on that column can
    do; folding (max(auc, 1 - auc)) ignores the direction. Missing values count as the
    column median, so a column that is missing more often in one language is also caught.
    """
    y = np.r_[np.zeros(len(df_en)), np.ones(len(df_fr))]
    out = {}
    for col in columns:
        x = pd.concat([df_en[col], df_fr[col]], ignore_index=True).astype(float)
        x = x.fillna(x.median()) if x.notna().any() else x.fillna(0.0)
        auc = roc_auc_score(y, x.to_numpy()) if x.nunique() > 1 else 0.5
        out[col] = max(auc, 1.0 - auc)
    return pd.Series(out, name="auc").sort_values(ascending=False)


def v2_bridge_columns(header: list[str], auc: pd.Series,
                      threshold: float = ADV_THRESHOLD) -> list[str]:
    """Translation-derived columns plus the native_* columns whose AUC is <= `threshold`.

    Translation-derived columns are kept even when they separate the languages: they are
    computed on the same English translation for every speech, so a difference reflects
    content (or translation style), not a different measurement.
    """
    cols = candidate_columns(header)
    keep_native = {c for c in cols if c.startswith(NATIVE_PREFIX) and auc.get(c, 1.0) <= threshold}
    return [c for c in cols if not c.startswith(NATIVE_PREFIX) or c in keep_native]


def old_v7_columns(header: list[str]) -> dict[str, list[str]]:
    """Per-target inputs of the v7 bridge (`--glove --extra`), for the comparison."""
    from hparis.v7_mimic import extra_bridge_columns

    added = extra_bridge_columns(header)
    return {config.TARGETS[0]: valence_bridge_columns(header, include_glove=True) + added,
            config.TARGETS[1]: arousal_bridge_columns(header, include_glove=True) + added}


class AveragedRegressor:
    """Weighted mean (equal weights by default) of fitted regressors exposing `predict(x)`."""

    def __init__(self, models: list[object], weights: list[float] | None = None) -> None:
        self.models = models
        self.weights = weights

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Weighted average of the members' predictions."""
        # Models pickled before `weights` existed have no such attribute: equal weights.
        return np.average([m.predict(x) for m in self.models], axis=0,
                          weights=getattr(self, "weights", None))


def make_mlp(seed: int = config.SEED, max_iter: int = 200, hidden: tuple[int, ...] = MLP_HIDDEN,
             alpha: float = 1e-3) -> TransformedTargetRegressor:
    """Median imputation, standardised inputs and target, two hidden layers, early stopping.

    The teacher's raw spread is tiny (std ~0.02), so the target is standardised too; the
    prediction is mapped back to the raw scale by `TransformedTargetRegressor`.
    """
    mlp = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, batch_size=512,
                       learning_rate_init=1e-3, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=8, max_iter=max_iter, random_state=seed)
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mlp)
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def make_lgbm(target: str, seed: int = config.SEED, n_jobs: int = 4,
              overrides: dict | None = None) -> lgb.LGBMRegressor:
    """LightGBM with the v7 bridge hyper-parameters of `target`, updated by `overrides`."""
    params = {**LGB_PARAMS_BY_TARGET[target], "n_jobs": n_jobs, **(overrides or {})}
    return lgb.LGBMRegressor(**params, random_state=seed)


@dataclass
class BridgeV2:
    """Per-target LightGBM (optionally + MLP) from comparable columns to the raw teacher.

    Exposes the interface `EmoBankMimic` uses on a bridge: `all_feature_cols`,
    `_cols_for(target)`, `models[target].predict(x)` and `fidelity[target]`.

    Attributes:
        feature_cols_by_target: input columns per target.
        use_mlp: "auto" keeps the MLP for a target only if it raises the out-of-fold
            fidelity; True / False force the choice.
        fidelity: out-of-fold Pearson of the retained regressor, per target.
        oof_fidelity: out-of-fold Pearson per target of `lgbm` and `lgbm_mlp`.
        adversarial: single-column AUC table used to select the native columns.
        lgbm_params: per-target LightGBM parameters overriding the v7 bridge ones.
        mlp_hidden, mlp_alpha: MLP hidden layer sizes and L2 penalty.
        lgbm_weight: weight of LightGBM in the LightGBM/MLP average (MLP gets 1 - weight).
        Defaults reproduce the original bridge; `PRESETS` holds searched alternatives.
    """

    feature_cols_by_target: dict[str, list[str]] = field(default_factory=dict)
    use_mlp: bool | str = "auto"
    n_folds: int = config.N_FOLDS
    seed: int = config.SEED
    n_jobs: int = 4
    models: dict = field(default_factory=dict)
    fidelity: dict = field(default_factory=dict)
    oof_fidelity: dict = field(default_factory=dict)
    mlp_kept: dict = field(default_factory=dict)
    adversarial: dict = field(default_factory=dict)
    lgbm_params: dict = field(default_factory=dict)
    mlp_hidden: tuple[int, ...] = MLP_HIDDEN
    mlp_alpha: float = 1e-3
    lgbm_weight: float = 0.5

    @property
    def all_feature_cols(self) -> list[str]:
        """Union of the input columns of both targets, in first-seen order."""
        cols: list[str] = []
        for t in config.TARGETS:
            cols.extend(c for c in self.feature_cols_by_target.get(t, []) if c not in cols)
        return cols

    def _cols_for(self, target: str) -> list[str]:
        return self.feature_cols_by_target[target]

    def fit(self, df_en: pd.DataFrame, teacher: dict[str, pd.Series]) -> BridgeV2:
        """Out-of-fold fidelity by sitting groups, then refit the retained model on all rows."""
        folds = list(group_folds(df_en, n_splits=self.n_folds))
        for t in config.TARGETS:
            x = df_en[self._cols_for(t)].to_numpy(dtype=np.float32)
            y = np.asarray(teacher[t], dtype=float)
            try_mlp = self.use_mlp is not False
            oof_l, oof_m = np.zeros(len(y)), np.zeros(len(y))
            w = self.lgbm_weight
            for tr, va in folds:
                oof_l[va] = self._lgbm(t).fit(x[tr], y[tr]).predict(x[va])
                if try_mlp:
                    oof_m[va] = self._mlp().fit(x[tr], y[tr]).predict(x[va])
            fid = {"lgbm": float(np.corrcoef(oof_l, y)[0, 1])}
            if try_mlp:
                fid["mlp"] = float(np.corrcoef(oof_m, y)[0, 1])
                fid["lgbm_mlp"] = float(np.corrcoef(w * oof_l + (1 - w) * oof_m, y)[0, 1])
            self.oof_fidelity[t] = fid
            keep = (self.use_mlp is True) or (self.use_mlp == "auto" and fid.get("lgbm_mlp", -1) > fid["lgbm"])
            self.mlp_kept[t] = bool(keep)
            self.fidelity[t] = fid["lgbm_mlp"] if keep else fid["lgbm"]
            lgbm = self._lgbm(t).fit(x, y)
            self.models[t] = (AveragedRegressor([lgbm, self._mlp().fit(x, y)], [w, 1 - w])
                              if keep else lgbm)
        return self

    def _lgbm(self, target: str) -> lgb.LGBMRegressor:
        return make_lgbm(target, self.seed, self.n_jobs, self.lgbm_params.get(target))

    def _mlp(self) -> TransformedTargetRegressor:
        return make_mlp(self.seed, hidden=tuple(self.mlp_hidden), alpha=self.mlp_alpha)


def oof_fidelity_old(df_en: pd.DataFrame, teacher: dict[str, pd.Series],
                     n_folds: int = config.N_FOLDS) -> dict[str, float]:
    """Out-of-fold fidelity of the v7 bridge (its columns and learners) on the same sample."""
    bridge = FrenchBridge(n_folds=n_folds, include_glove=True,
                          feature_cols_by_target=old_v7_columns(list(df_en.columns)))
    folds = list(group_folds(df_en, n_splits=n_folds))
    out = {}
    for t in config.TARGETS:
        x = df_en[bridge._cols_for(t)].to_numpy(dtype=np.float32)
        y = np.asarray(teacher[t], dtype=float)
        oof = np.zeros(len(y))
        for tr, va in folds:
            oof[va] = bridge._fit_model(x[tr], y[tr], t).predict(x[va])
        out[t] = float(np.corrcoef(oof, y)[0, 1])
    return out


def build_sample(teacher_fn, per_source: int = 75_000, n_french: int = 20_000,
                 chunksize: int = 20_000, path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Stream the train file once: English speeches scored by the teacher, a French sample.

    Returns {"en": numeric columns + source/date + teacher targets, "fr": numeric columns}.
    The text is scored chunk by chunk and dropped, so at most one chunk of text is held
    in memory. `teacher_fn(text) -> DataFrame[TARGETS]` gives the raw teacher score.
    """
    path = path or config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    header = list(pd.read_csv(path, nrows=0).columns)
    numeric = candidate_columns(header)
    usecols = [config.ID_COL, "source", "date", config.TEXT_COL, *numeric]
    counts = pd.read_csv(path, usecols=["source"])["source"].value_counts()
    frac_en = min(1.0, 1.08 * per_source / counts.reindex(sorted(ENGLISH)).min())
    frac_fr = min(1.0, 1.2 * n_french / counts.reindex(sorted(FRENCH)).sum())
    rng = np.random.default_rng(config.SEED)
    en_parts, fr_parts = [], []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize,
                             dtype={c: np.float32 for c in numeric}):
        en = chunk[chunk["source"].isin(ENGLISH)]
        en = en.sample(frac=frac_en, random_state=int(rng.integers(1 << 31)))
        if len(en):
            scores = teacher_fn(en[config.TEXT_COL])
            targets = pd.DataFrame({t: scores[t].to_numpy(dtype=np.float32) for t in config.TARGETS},
                                   index=en.index)
            en_parts.append(pd.concat([en.drop(columns=config.TEXT_COL), targets], axis=1))
        fr = chunk[chunk["source"].isin(FRENCH)]
        fr = fr.sample(frac=frac_fr, random_state=int(rng.integers(1 << 31)))
        fr_parts.append(fr.drop(columns=config.TEXT_COL))
        del chunk
    df_en = pd.concat(en_parts, ignore_index=True).sample(frac=1.0, random_state=config.SEED)
    df_en = df_en.groupby("source").head(per_source).reset_index(drop=True)
    df_fr = pd.concat(fr_parts, ignore_index=True).sample(frac=1.0, random_state=config.SEED)
    return {"en": df_en, "fr": df_fr.head(n_french).reset_index(drop=True)}


def rescore_sample(sample: dict[str, pd.DataFrame], teacher_fn, chunksize: int = 20_000,
                   path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Replace the teacher targets of a cached English sample by those of `teacher_fn`.

    The cache keeps no text, so the train file is streamed once and only the cached English
    speeches (matched by id) are scored. Row order and the French sample are unchanged.
    """
    path = path or config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    df_en = sample["en"]
    wanted = set(df_en[config.ID_COL])
    scored = []
    for chunk in pd.read_csv(path, usecols=[config.ID_COL, config.TEXT_COL], chunksize=chunksize):
        chunk = chunk[chunk[config.ID_COL].isin(wanted)].drop_duplicates(config.ID_COL)
        if len(chunk):
            scores = teacher_fn(chunk[config.TEXT_COL])
            scored.append(pd.DataFrame({t: scores[t].to_numpy(dtype=np.float32)
                                        for t in config.TARGETS},
                                       index=chunk[config.ID_COL].to_numpy()))
        del chunk
    targets = pd.concat(scored).reindex(df_en[config.ID_COL].to_numpy())
    if targets.isna().any().any():
        raise ValueError(f"{int(targets.isna().any(axis=1).sum())} cached speeches not found")
    df_en = df_en.copy()
    for t in config.TARGETS:
        df_en[t] = targets[t].to_numpy()
    return {**sample, "en": df_en}


def run_audit(sample: dict[str, pd.DataFrame], n_adv: int = 20_000,
              threshold: float = ADV_THRESHOLD, use_mlp: bool | str = "auto",
              compare_old: bool = True, preset: str = "default") -> tuple[BridgeV2, dict]:
    """Adversarial AUC, then fidelity of the old v7 columns, v2 columns and v2 + MLP.

    `preset` names the BridgeV2 hyper-parameters in `PRESETS`.
    """
    df_en, df_fr = sample["en"], sample["fr"]
    header = [c for c in df_en.columns if c not in config.TARGETS]
    cols = candidate_columns(header)
    en_adv = df_en.sample(n=min(n_adv, len(df_en)), random_state=config.SEED)
    auc = adversarial_auc(en_adv, df_fr.head(n_adv), cols)
    selected = v2_bridge_columns(header, auc, threshold)
    teacher = {t: df_en[t] for t in config.TARGETS}
    report = {"n_english": len(df_en), "by_source": df_en["source"].value_counts().to_dict(),
              "flagged": auc[auc > threshold].round(4).to_dict(), "n_inputs": len(selected),
              "dropped_native": [c for c in cols if c.startswith(NATIVE_PREFIX) and c not in selected]}
    if compare_old:
        start = time.perf_counter()
        report["oof_old_v7_columns"] = oof_fidelity_old(df_en, teacher)
        report["old_seconds"] = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    bridge = BridgeV2(feature_cols_by_target={t: selected for t in config.TARGETS}, use_mlp=use_mlp,
                      **PRESETS[preset])
    report["preset"] = preset
    bridge.fit(df_en, teacher)
    bridge.adversarial = auc.round(4).to_dict()
    report["oof_v2"] = bridge.oof_fidelity
    report["mlp_kept"] = bridge.mlp_kept
    report["v2_seconds"] = round(time.perf_counter() - start, 1)
    return bridge, report


def main(argv: list[str] | None = None) -> None:
    """CLI: `sample` (build the cached English sample) or `audit` (AUC + fidelity table)."""
    from hparis.v7_mimic import neural_teacher

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--per-source", type=int, default=75_000)
    s.add_argument("--out", type=Path, default=CACHE_FILE)
    a = sub.add_parser("audit")
    a.add_argument("--cache", type=Path, default=CACHE_FILE)
    a.add_argument("--out", type=Path, default=config.DATA_PROCESSED / "bridge2_audit.json")
    args = p.parse_args(argv)
    if args.cmd == "sample":
        start = time.perf_counter()
        sample = build_sample(neural_teacher().teacher_scores, per_source=args.per_source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(sample, args.out)
        print(f"{len(sample['en'])} EN / {len(sample['fr'])} FR -> {args.out} "
              f"({time.perf_counter() - start:.0f}s)", sample["en"]["source"].value_counts().to_dict())
    else:
        _, report = run_audit(joblib.load(args.cache))
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    from hparis.bridge_v2 import main as package_main

    package_main()
