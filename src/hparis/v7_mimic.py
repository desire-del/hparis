# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""v7 "EmoBank mimic": imitate a chunk-level EmoBank scorer, keeping its raw scale.

Hypothesis: the targets `*_chunks_weighted_mean` look like text chunks scored by a model
trained on EmoBank-like valence / arousal ratings, then averaged weighted by length. This
module builds the most faithful imitation we can train from scratch:

1. Teacher: the `hparis.emobank` TF-IDF + Ridge recipe trained on EmoBank only (no SemEval),
   tuned per axis on EmoBank `dev`.
2. English speeches: teacher applied sentence by sentence, word-count weighted mean, mapped
   from the 1-5 rating scale to [0, 1] with (r - 1) / 4. No per-language standardisation,
   so genuine level differences between parliaments are kept.
3. French (and any non-English) speeches: `FrenchBridge` regressors learn the raw teacher
   value from translation-derived columns on English speeches; their raw prediction is used
   as is (no shrinkage towards a language mean).
4. Output: the teacher's mean is kept; the spread is rescaled once, over all parliaments of
   the calibration set together, to the spread of EmoBank human ratings (as in v6).

Options: `--teacher neural` replaces the TF-IDF teacher by the from-scratch PPMI+SVD model
(`hparis.emobank_neural`, still sentence level and on the raw rating scale); `--bridge v2`
uses `hparis.bridge_v2` (adversarially screened columns, LightGBM + MLP).

    python -m hparis.v7_mimic fit --glove --extra   # -> models/v7_mimic.joblib
    python -m hparis.v7_mimic fit --teacher neural --bridge v2 --per-source 75000 \
        --cache data/processed/bridge2_sample.joblib --out models/v7_mimic_neural_bridge2.joblib
    python -m hparis.v7_mimic fit --teacher neural --bridge v2 \
        --teacher-path models/emobank_neural_polit.joblib \
        --cache data/processed/bridge2_sample.joblib \
        --rescore data/processed/bridge2_sample_polit.joblib --out models/v7_mimic_polit.joblib
    python -m hparis.v7_mimic validate   # validity checks and comparison with v6
    python -m hparis.v7_mimic submit     # full test set -> submissions/s1_emobank_mimic.csv
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.bridge import FrenchBridge, arousal_bridge_columns, valence_bridge_columns
from hparis.columns import REACTION_COLS
from hparis.emobank import AXES, fit_text_model, human_output_scale
from hparis.ensemble_text import ENGLISH, _language, chunked_model

MIMIC_FILE = config.MODELS_DIR / "v7_mimic.joblib"
CALIBRATION_FILE = config.DATA_RAW / "sample_x_test.csv"
SUBMISSION_FILE = config.SUBMISSIONS_DIR / "s1_emobank_mimic.csv"
BASE_COLUMNS = [config.ID_COL, "source", config.TEXT_COL]
AXES_NAME = {target: axis for axis, target in AXES.items()}


NEURAL_FILE = config.MODELS_DIR / "emobank_neural.joblib"


def rating_to_unit(values: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Map EmoBank 1-5 ratings to [0, 1] (affine, so the scale is not re-estimated)."""
    return (values - 1.0) / 4.0


class RatingScaleTeacher:
    """Expose a `DualAxisNeuralModel` on the raw 1-5 rating scale (no clipping).

    `DualAxisNeuralModel.predict` clips to [0, 1]; the mimic needs the unclipped rating so
    that `rating_to_unit` gives the same raw scale as the TF-IDF teacher.
    """

    def __init__(self, model: object) -> None:
        self.model = model

    def predict(self, texts) -> np.ndarray:
        """[V, A] ratings on EmoBank's 1-5 scale, shape (n, 2)."""
        return self.model.predict_1_5(texts)


def neural_teacher(path: Path = NEURAL_FILE) -> EmoBankMimic:
    """Unfitted mimic whose sentence teacher is the from-scratch PPMI+SVD neural model."""
    bundle = joblib.load(path)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    mimic = EmoBankMimic(text_model=RatingScaleTeacher(model), chunk_words=1)
    mimic.report["teacher"] = {"kind": "neural", "file": Path(path).name}
    return mimic


@dataclass
class EmoBankMimic:
    """EmoBank-only sentence teacher for English, raw-scale bridge for other languages.

    Attributes:
        text_model: fitted `DualAxisTextModel` predicting EmoBank 1-5 ratings.
        chunk_words: chunk size for the teacher (1 = one sentence per chunk, as in v6).
        bridge: fitted `FrenchBridge`; only its per-target regressors are used at inference.
        center, gain: per-target affine output map `center + gain * (raw - center)`.
        report: training and calibration statistics, for documentation.
    """

    text_model: object = None
    chunk_words: int = 1
    bridge: FrenchBridge | None = None
    center: dict[str, float] = field(default_factory=dict)
    gain: dict[str, float] = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    def required_columns(self) -> list[str]:
        """Columns to read: id, parliament, text and the bridge inputs."""
        cols = list(BASE_COLUMNS)
        if self.bridge is not None:
            cols += [c for c in self.bridge.all_feature_cols if c not in cols]
        return cols

    def teacher_scores(self, text: pd.Series) -> pd.DataFrame:
        """Sentence-level teacher, word-weighted per speech, on the [0, 1] rating scale."""
        clean = text.fillna("").astype(str)
        return rating_to_unit(chunked_model(self.text_model, clean, self.chunk_words))

    def bridge_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw bridge prediction of the teacher value (no spread shrinkage, no re-centring)."""
        out = {}
        for target in config.TARGETS:
            x = df[self.bridge._cols_for(target)].to_numpy(dtype=np.float32)
            out[target] = self.bridge.models[target].predict(x)
        return pd.DataFrame(out, index=df.index)

    def raw_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Teacher on English speeches, bridge elsewhere; both on the teacher's raw scale."""
        is_en = (_language(df) == "en").to_numpy()
        raw = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
        if is_en.any():
            raw.loc[is_en, :] = self.teacher_scores(df.loc[is_en, config.TEXT_COL]).to_numpy()
        if (~is_en).any():
            raw.loc[~is_en, :] = self.bridge_scores(df.loc[~is_en]).to_numpy()
        return raw

    def fit_bridge(self, df_en: pd.DataFrame, n_folds: int = config.N_FOLDS,
                   include_glove: bool = False, extra: bool = False) -> EmoBankMimic:
        """Fit the bridge on English speeches to reproduce the raw teacher score.

        `df_en` needs `source`, `date` (sitting groups for the out-of-fold fidelity), the
        text and the bridge columns. Reaction cues are always excluded by the column
        selectors of `hparis.bridge`; the provided `glove_mean_*` columns only when asked.
        `extra` adds `extra_bridge_columns` to both axes.
        """
        teacher = self.teacher_scores(df_en[config.TEXT_COL])
        header = list(df_en.columns)
        by_target = {}
        if extra:
            added = extra_bridge_columns(header)
            by_target = {
                config.TARGETS[0]: valence_bridge_columns(header, include_glove=include_glove) + added,
                config.TARGETS[1]: arousal_bridge_columns(header, include_glove=include_glove) + added,
            }
        self.bridge = FrenchBridge(n_folds=n_folds, include_glove=include_glove,
                                   feature_cols_by_target=by_target)
        self.bridge.fit(df_en, {t: teacher[t] for t in config.TARGETS})
        self.report["bridge"] = {
            "n_english": len(df_en),
            "n_folds": n_folds,
            "include_glove": include_glove,
            "extra_columns": extra,
            "oof_pearson": {AXES_NAME[t]: round(r, 4) for t, r in self.bridge.fidelity.items()},
            "teacher_mean_std": {AXES_NAME[t]: (round(float(teacher[t].mean()), 4),
                                                round(float(teacher[t].std()), 4))
                                 for t in config.TARGETS},
        }
        return self

    def calibrate(self, df: pd.DataFrame, target_std: dict[str, float]) -> EmoBankMimic:
        """Set the output spread to `target_std`, keeping the mean of the raw scores.

        The standard deviation is computed over all rows of `df` together, never per
        parliament, so the differences between parliaments are scaled, not removed.
        """
        raw = self.raw_scores(df)
        for t in config.TARGETS:
            self.center[t] = float(raw[t].mean())
            self.gain[t] = float(target_std[t] / raw[t].std())
        self.report["calibration"] = {
            "n_rows": len(df),
            "raw_mean_std": {AXES_NAME[t]: (round(self.center[t], 4), round(float(raw[t].std()), 4))
                             for t in config.TARGETS},
            "gain": {AXES_NAME[t]: round(g, 4) for t, g in self.gain.items()},
        }
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Valence and arousal in [0, 1], one row per speech, indexed like `df`."""
        raw = self.raw_scores(df)
        out = {t: (self.center[t] + self.gain[t] * (raw[t] - self.center[t])).clip(0.0, 1.0)
               for t in config.TARGETS}
        return pd.DataFrame(out, index=df.index)

    def save(self, path: Path = MIMIC_FILE) -> None:
        """Persist the fitted model (self-contained, no external file needed to predict)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = MIMIC_FILE) -> EmoBankMimic:
        """Load a fitted model saved with `save`."""
        return joblib.load(path)



def extra_bridge_columns(header: list[str]) -> list[str]:
    """English-translation columns the v6 selectors leave out, for both axes.

    These are the `en_*` densities used by neither axis and three NRC dominance statistics.
    Source-language surface columns (lengths, punctuation) are not added: they are measured
    on the original text, so French and English values are not comparable.
    """
    selected = set(valence_bridge_columns(header, include_glove=True))
    selected |= set(arousal_bridge_columns(header, include_glove=True))
    unused_en = [c for c in header if c.startswith("en_") and c not in selected]
    dominance = [c for c in ("nrc_D_min", "nrc_D_max", "nrc_D_q90") if c in header]
    return [c for c in unused_en + dominance if c not in REACTION_COLS]


def bridge_input_columns(header: list[str], include_glove: bool = False,
                         extra: bool = False) -> list[str]:
    """Union of the valence and arousal bridge columns available in `header`."""
    cols = valence_bridge_columns(header, include_glove=include_glove)
    cols += arousal_bridge_columns(header, include_glove=include_glove)
    if extra:
        cols += extra_bridge_columns(header)
    return list(dict.fromkeys(cols))


def sample_english(per_source: int, columns: list[str], frac: float = 0.12,
                   chunksize: int = 50_000) -> pd.DataFrame:
    """Random English speeches from the train file, `per_source` per parliament at most.

    The file is read in chunks and only a random fraction of each chunk is kept, so the
    whole train set is never held in memory. Numeric columns are read as float32.
    """
    path = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    numeric = [c for c in columns if c not in (*BASE_COLUMNS, "date")]
    rng = np.random.default_rng(config.SEED)
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize,
                             dtype={c: np.float32 for c in numeric}):
        english = chunk[chunk["source"].isin(ENGLISH)]
        if len(english):
            parts.append(english.sample(frac=frac, random_state=int(rng.integers(1 << 31))))
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=config.SEED)
    return df.groupby("source").head(per_source).reset_index(drop=True)


def fit_mimic(per_source: int = 20_000, n_folds: int = config.N_FOLDS,
              include_glove: bool = False, extra: bool = False, teacher: str = "tfidf",
              bridge: str = "v1", cache: Path | None = None,
              teacher_path: Path | None = None, rescore: Path | None = None,
              punctuation: bool = False, bridge_preset: str = "default") -> EmoBankMimic:
    """Train (or load) the teacher, fit the bridge and calibrate the output spread.

    `teacher="neural"` uses `models/emobank_neural.joblib` (or `teacher_path`, e.g. the
    variant retrained with political labels) instead of the TF-IDF teacher.
    `bridge="v2"` uses `hparis.bridge_v2` (adversarially screened columns, LightGBM + MLP);
    its English sample is read from `cache` when the file exists, else built and saved there.
    `rescore` (bridge v2 only): the cached sample is re-scored with the current teacher and
    saved to this path, or read from it when it already exists.
    `bridge_preset` (bridge v2 only) names the hyper-parameters in `bridge_v2.PRESETS`.
    """
    start = time.perf_counter()
    if teacher == "neural":
        model = neural_teacher(teacher_path or NEURAL_FILE)
    else:
        text_model, teacher_report = fit_text_model(use_semeval=False, punctuation=punctuation)
        model = EmoBankMimic(text_model=text_model, chunk_words=1)
        model.report["teacher"] = teacher_report
        print("teacher (EmoBank only):", json.dumps({k: teacher_report[k] for k in
                                                     ("alpha", "test_pearson", "test_spearman")}))

    if bridge == "v2":
        from hparis import bridge_v2

        if rescore is not None and Path(rescore).exists():
            sample = joblib.load(rescore)
        elif cache is not None and Path(cache).exists():
            sample = joblib.load(cache)
            if rescore is not None:
                sample = bridge_v2.rescore_sample(sample, model.teacher_scores)
                Path(rescore).parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(sample, rescore)
        else:
            sample = bridge_v2.build_sample(model.teacher_scores, per_source=per_source)
            if cache is not None:
                Path(cache).parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(sample, cache)
        model.bridge, model.report["bridge"] = bridge_v2.run_audit(sample, preset=bridge_preset)
        del sample
    else:
        header = list(pd.read_csv(config.DATA_RAW / f"{config.TRAIN_FILE}.csv", nrows=0).columns)
        cols = list(dict.fromkeys([*BASE_COLUMNS, "date", *bridge_input_columns(header, include_glove, extra)]))
        df_en = sample_english(per_source, cols)
        print(f"bridge sample: {len(df_en)} English speeches", df_en["source"].value_counts().to_dict())
        model.fit_bridge(df_en, n_folds=n_folds, include_glove=include_glove, extra=extra)
        del df_en
    print("bridge:", json.dumps(model.report["bridge"]))

    calib = pd.read_csv(CALIBRATION_FILE, usecols=model.required_columns())
    human_std = {t: sd for t, (_, sd) in human_output_scale().items()}
    model.calibrate(calib, human_std)
    print("calibration:", json.dumps(model.report["calibration"]))
    model.report["fit_seconds"] = round(time.perf_counter() - start, 1)
    return model


def _checks_summary(checks: pd.DataFrame) -> str:
    """'passed/available' count of a `run_checks` table."""
    return f"{int(checks.ok.fillna(False).sum())}/{int(checks.ok.notna().sum())}"


def validate(model: EmoBankMimic, v6_path: Path = config.MODELS_DIR / "ensemble_v6.joblib") -> None:
    """Validity checks (ALL / EN / FR), agreement with v6 and level per parliament."""
    from hparis.ensemble import EnsembleScorer
    from hparis.validity_checks import CONVERGENT, LENGTH_COL, run_checks

    v6 = EnsembleScorer.load(v6_path)
    extra = [col for _, col, _ in CONVERGENT] + REACTION_COLS + [LENGTH_COL]
    cols = list(dict.fromkeys(model.required_columns() + v6.required_columns() + extra))
    header = set(pd.read_csv(CALIBRATION_FILE, nrows=0).columns)
    df = pd.read_csv(CALIBRATION_FILE, usecols=[c for c in cols if c in header])

    start = time.perf_counter()
    pred = model.predict(df)
    print(f"v7 predicted {len(df)} rows in {time.perf_counter() - start:.1f}s")
    pred_v6 = v6.predict(df)

    lang = _language(df)
    for name, mask in (("ALL", lang.notna()), ("EN", lang == "en"), ("FR", lang == "fr")):
        checks = run_checks(df[mask], pred[mask])
        print(f"\n[{name}] validity {_checks_summary(checks)}")
        with pd.option_context("display.width", 160):
            print(checks.round(4).to_string(index=False))

    rows = []
    for source, idx in df.groupby("source").groups.items():
        row = {"source": source, "n": len(idx)}
        for t in config.TARGETS:
            axis = AXES_NAME[t]
            row[f"{axis}_mean"] = pred.loc[idx, t].mean()
            row[f"{axis}_std"] = pred.loc[idx, t].std()
            row[f"{axis}_v6_mean"] = pred_v6.loc[idx, t].mean()
            row[f"{axis}_v6_std"] = pred_v6.loc[idx, t].std()
            row[f"{axis}_r_v6"] = np.corrcoef(pred.loc[idx, t], pred_v6.loc[idx, t])[0, 1]
            row[f"{axis}_rho_v6"] = pred.loc[idx, t].corr(pred_v6.loc[idx, t], method="spearman")
        rows.append(row)
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nper parliament (v7 vs v6):")
        print(table.round(4).to_string(index=False))
    for t in config.TARGETS:
        print(f"{AXES_NAME[t]} all rows: v7 mean={pred[t].mean():.4f} std={pred[t].std():.4f}, "
              f"corr v6={np.corrcoef(pred[t], pred_v6[t])[0, 1]:.4f}")


def check_submission(path: Path, template: Path = config.SUBMISSION_TEMPLATE) -> None:
    """Fail unless `path` has the template's columns, ids and order, no NaN, values in [0, 1]."""
    sub = pd.read_csv(path)
    ref = pd.read_csv(template, usecols=[config.ID_COL])
    if list(sub.columns) != list(pd.read_csv(template, nrows=0).columns):
        raise ValueError(f"columns differ from the template: {list(sub.columns)}")
    if len(sub) != len(ref) or not (sub[config.ID_COL].to_numpy() == ref[config.ID_COL].to_numpy()).all():
        raise ValueError("ids or order differ from the template")
    values = sub[config.TARGETS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
        raise ValueError("NaN, infinite or out-of-range predictions")
    print(f"{path}: {len(sub)} rows, columns and id order match the template, no NaN, in [0, 1]")
    print(sub[config.TARGETS].describe().round(4).to_string())


def main(argv: list[str] | None = None) -> None:
    """CLI: `fit`, `validate` or `submit`."""
    from hparis.live_predict import predict_csv

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    fit_p = sub.add_parser("fit")
    fit_p.add_argument("--per-source", type=int, default=20_000)
    fit_p.add_argument("--glove", action="store_true",
                       help="add the provided glove_mean_* columns to the bridge inputs")
    fit_p.add_argument("--extra", action="store_true",
                       help="add the unused en_* densities and nrc_D_min/max/q90 to the bridge")
    fit_p.add_argument("--teacher", choices=("tfidf", "neural"), default="tfidf",
                       help="sentence teacher: TF-IDF Ridge (default) or the PPMI+SVD neural model")
    fit_p.add_argument("--bridge", choices=("v1", "v2"), default="v1",
                       help="v2: adversarially screened columns, LightGBM + MLP (hparis.bridge_v2)")
    fit_p.add_argument("--cache", type=Path, default=None,
                       help="bridge v2 English sample (read if present, written otherwise)")
    fit_p.add_argument("--teacher-path", type=Path, default=None,
                       help="neural teacher file (default models/emobank_neural.joblib)")
    fit_p.add_argument("--rescore", type=Path, default=None,
                       help="re-score the cached sample with this teacher and save it here")
    fit_p.add_argument("--punctuation", action="store_true",
                       help="use the punctuation-aware EmoBank teacher")
    fit_p.add_argument("--bridge-preset", choices=("default", "tuned"), default="default",
                       help="bridge v2 hyper-parameters (hparis.bridge_v2.PRESETS)")
    fit_p.add_argument("--out", type=Path, default=MIMIC_FILE)
    val_p = sub.add_parser("validate")
    val_p.add_argument("--model", type=Path, default=MIMIC_FILE)
    sub_p = sub.add_parser("submit")
    sub_p.add_argument("--model", type=Path, default=MIMIC_FILE)
    sub_p.add_argument("--chunksize", type=int, default=2_000)
    sub_p.add_argument("--out", type=Path, default=SUBMISSION_FILE)
    args = p.parse_args(argv)

    if args.cmd == "fit":
        model = fit_mimic(per_source=args.per_source, include_glove=args.glove, extra=args.extra,
                          teacher=args.teacher, bridge=args.bridge, cache=args.cache,
                          teacher_path=args.teacher_path, rescore=args.rescore,
                          punctuation=args.punctuation, bridge_preset=args.bridge_preset)
        model.save(args.out)
        print(f"saved -> {args.out} ({model.report['fit_seconds']}s)")
    elif args.cmd == "validate":
        validate(EmoBankMimic.load(args.model))
    else:
        start = time.perf_counter()
        model = EmoBankMimic.load(args.model)
        test_file = config.DATA_RAW / f"{config.TEST_FILE}.csv"
        submission = predict_csv(model, test_file, nrows=None, chunksize=args.chunksize)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(args.out, index=False)
        print(f"{len(submission)} rows in {time.perf_counter() - start:.0f}s")
        check_submission(args.out)


if __name__ == "__main__":
    # Run through the package so the pickled class is hparis.v7_mimic.EmoBankMimic.
    from hparis.v7_mimic import main as package_main

    package_main()
