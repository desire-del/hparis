# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Fit the denoising student (`hparis.student`) and build teacher/student blends.

Pipeline (`python -m hparis.student_fit fit`):
1. stratified sample of train speeches (same count per parliament, seeded);
2. teacher scores from three fitted unsupervised predictors (v5 and v6 ensembles, v7 EmoBank
   mimic), streamed chunk by chunk so the speech texts never sit in memory all at once;
3. teacher per axis = mean of standardised scores (valence: v5 + v7, arousal: v6 + v7),
   standardised over the whole sample (not per language, so the parliament gaps survive);
4. out-of-fold fidelity of the student, GroupKFold by sitting (source + date), overall and per
   parliament, plus gain importance; then the final student on all rows, `models/student.joblib`;
5. student z-scores on the whole test file (cached in data/processed/).

`python -m hparis.student_fit blend --teacher-files a.csv b.csv c.csv --weights 0 0.5 1`
mixes a teacher recomputed from already-written 0-1 prediction files of the same three
models (order: v5, v6, v7; matched on id) with the student, and writes one CSV per weight.

Live inference needs: weight 1 -> only `models/student.joblib` and the provided numeric columns
(`hparis.student.predict_file`, ~4 s for 10,000 rows); any weight < 1 -> also the three
teacher models (`load_teachers`) and the speech text, since the teacher reads the text.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config
from hparis.groups import group_folds
from hparis.student import StudentModel, student_columns

V, A = config.TARGETS
TEACHER_FILES = {"v5": "ensemble_v5_candidate.joblib", "v6": "ensemble_v6.joblib",
                 "v7": "v7_mimic.joblib"}
# Which predictors make the teacher of each axis (v5 is weak on arousal, v6 on valence).
TEACHER_MIX = {V: ("v5", "v7"), A: ("v6", "v7")}
TRAIN_CSV = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
TEST_CSV = config.DATA_RAW / f"{config.TEST_FILE}.csv"
TEACHER_CACHE = config.DATA_PROCESSED / "student_teacher_train.csv"
TEST_CACHE = config.DATA_PROCESSED / "student_test_z.csv"
REPORT_FILE = config.ROOT / "reports" / "student_fit.json"


def zscore(x: pd.Series | np.ndarray) -> np.ndarray:
    """Standardise over all values (population std)."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std()


def stratified_ids(n: int, path: Path = TRAIN_CSV) -> pd.Index:
    """Seeded sample of `n` ids, equally split across parliaments."""
    meta = pd.concat(pd.read_csv(path, usecols=[config.ID_COL, "source"], chunksize=200_000))
    per = n // meta["source"].nunique()
    picked = meta.groupby("source", group_keys=False).sample(n=per, random_state=config.SEED)
    return pd.Index(picked[config.ID_COL].sort_values().to_numpy())


def iter_rows(path: Path, ids: pd.Index, columns: list[str], chunksize: int = 50_000):
    """Yield chunks of `path` restricted to `ids` and `columns` (id always included)."""
    cols = list(dict.fromkeys([config.ID_COL, *columns]))
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize):
        part = chunk[chunk[config.ID_COL].isin(ids)]
        if len(part):
            yield part


def load_teachers(models_dir: Path = config.MODELS_DIR) -> dict:
    """Load the three fitted predictors by short name."""
    from hparis.ensemble import EnsembleScorer
    from hparis.v7_mimic import EmoBankMimic
    return {"v5": EnsembleScorer.load(models_dir / TEACHER_FILES["v5"]),
            "v6": EnsembleScorer.load(models_dir / TEACHER_FILES["v6"]),
            "v7": EmoBankMimic.load(models_dir / TEACHER_FILES["v7"])}


def score_teachers(ids: pd.Index, path: Path = TRAIN_CSV, batch: int = 5_000) -> pd.DataFrame:
    """Raw 0-1 scores of every predictor on the sampled rows: id, source, `<name>_<target>`."""
    models = load_teachers()
    cols = sorted(set().union(*(m.required_columns() for m in models.values())))
    out = []
    for chunk in iter_rows(path, ids, cols):
        for start in range(0, len(chunk), batch):
            part = chunk.iloc[start:start + batch]
            res = part[[config.ID_COL, "source"]].copy()
            for name, model in models.items():
                pred = model.predict(part)
                for t in config.TARGETS:
                    res[f"{name}_{t}"] = pred[t].to_numpy()
            out.append(res)
        print(f"teacher: {sum(len(o) for o in out)} rows scored", flush=True)
    return pd.concat(out, ignore_index=True)


def build_teacher(raw: pd.DataFrame) -> pd.DataFrame:
    """Teacher z-score per axis: standardised mean of the standardised member scores."""
    return pd.DataFrame({t: zscore(np.mean([zscore(raw[f"{m}_{t}"]) for m in TEACHER_MIX[t]],
                                           axis=0))
                         for t in config.TARGETS}, index=raw.index)


def corr_by_source(pred: pd.DataFrame, ref: pd.DataFrame, source: pd.Series) -> dict:
    """Pearson r per target, overall and per parliament."""
    out = {}
    for t in pred.columns:
        r = {"all": round(float(np.corrcoef(pred[t], ref[t])[0, 1]), 4)}
        for s in sorted(source.unique()):
            m = (source == s).to_numpy()
            r[s] = round(float(np.corrcoef(pred[t][m], ref[t][m])[0, 1]), 4)
        out[t] = r
    return out


def out_of_fold(df: pd.DataFrame, teacher: pd.DataFrame, n_folds: int = config.N_FOLDS
                ) -> pd.DataFrame:
    """Out-of-fold raw student predictions, GroupKFold by sitting."""
    oof = pd.DataFrame(np.nan, index=df.index, columns=teacher.columns)
    for k, (tr, va) in enumerate(group_folds(df, n_folds)):
        model = StudentModel().fit(df.iloc[tr], teacher.iloc[tr])
        oof.iloc[va] = model.predict_raw(df.iloc[va]).to_numpy()
        print(f"fold {k + 1}/{n_folds} done", flush=True)
    return oof


def fit(n_rows: int = 150_000, n_folds: int = config.N_FOLDS) -> StudentModel:
    """Run steps 1-5 of the module docstring; writes the model, caches and the report."""
    t0 = time.time()
    ids = stratified_ids(n_rows)
    if TEACHER_CACHE.exists():
        raw = pd.read_csv(TEACHER_CACHE)
    else:
        raw = score_teachers(ids)
        TEACHER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(TEACHER_CACHE, index=False)
    header = list(pd.read_csv(TRAIN_CSV, nrows=0).columns)
    surface, other = student_columns(header)
    feats = pd.concat(iter_rows(TRAIN_CSV, ids, ["source", "date", *surface, *other])).copy()
    df = feats.set_index(config.ID_COL).loc[raw[config.ID_COL]].reset_index()
    teacher = build_teacher(raw)
    t_teacher = time.time() - t0

    oof = out_of_fold(df, teacher, n_folds)
    z_stats = {t: (float(oof[t].mean()), float(oof[t].std())) for t in oof.columns}
    members = pd.DataFrame({f"{m}_{t}": raw[f"{m}_{t}"] for t in config.TARGETS
                            for m in TEACHER_MIX[t]})
    t1 = time.time()
    model = StudentModel().fit(df, teacher, z_stats=z_stats)
    t_fit = time.time() - t1
    model.report = {
        "n_rows": len(df), "n_folds": n_folds, "n_features": len(model.feature_names),
        "teacher_mix": {t: list(v) for t, v in TEACHER_MIX.items()},
        "oof_pearson_vs_teacher": corr_by_source(oof, teacher, df["source"]),
        "oof_pearson_vs_members": {
            c: round(float(np.corrcoef(oof[c.split("_", 1)[1]], members[c])[0, 1]), 4)
            for c in members.columns},
        "teacher_pearson_vs_members": {
            c: round(float(np.corrcoef(teacher[c.split("_", 1)[1]], members[c])[0, 1]), 4)
            for c in members.columns},
        "importance_top15": {t: {k: round(float(v), 4) for k, v in model.importance(t).items()}
                             for t in config.TARGETS},
        "seconds": {"teacher_and_load": round(t_teacher, 1), "final_fit": round(t_fit, 1)},
    }
    model.save()
    REPORT_FILE.write_text(json.dumps(model.report, indent=2), encoding="utf-8")
    print(json.dumps(model.report, indent=2))
    return model


def student_test_z(model: StudentModel, path: Path = TEST_CSV) -> pd.DataFrame:
    """Student z-scores on the whole test file (cached)."""
    if TEST_CACHE.exists():
        return pd.read_csv(TEST_CACHE)
    parts = []
    for chunk in pd.read_csv(path, usecols=model.required_columns(), chunksize=50_000):
        z = model.predict_z(chunk)
        z.insert(0, config.ID_COL, chunk[config.ID_COL].to_numpy())
        parts.append(z)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(TEST_CACHE, index=False)
    return out


def teacher_from_files(files: list[Path], ids: pd.Series) -> pd.DataFrame:
    """Teacher z-score from 0-1 prediction files of v5, v6, v7 (in that order), on `ids`."""
    preds = {name: pd.read_csv(f).set_index(config.ID_COL).loc[ids]
             for name, f in zip(("v5", "v6", "v7"), files, strict=True)}
    raw = pd.DataFrame({f"{m}_{t}": preds[m][t].to_numpy() for t in config.TARGETS
                        for m in TEACHER_MIX[t]})
    return build_teacher(raw)


def blend(model: StudentModel, teacher_z: pd.DataFrame, student_z: pd.DataFrame,
          weight: float) -> pd.DataFrame:
    """(1 - weight) * teacher + weight * student, re-standardised, on the 0-1 scale.

    With weight 1 the stored student statistics are kept (same output as live inference).
    """
    out = {}
    for t in config.TARGETS:
        mix = (1.0 - weight) * teacher_z[t].to_numpy() + weight * student_z[t].to_numpy()
        z = mix if weight == 1.0 else zscore(mix)
        mu, sd = model.output_scale[t]
        out[t] = np.clip(mu + sd * z, 0.0, 1.0)
    return pd.DataFrame(out)


def write_blends(teacher_files: list[Path], weights: list[float], out_dir: Path,
                 prefix: str = "student_w") -> list[Path]:
    """Write one full-test CSV per weight, columns and id order of the submission template."""
    model = StudentModel.load()
    template = pd.read_csv(config.SUBMISSION_TEMPLATE)
    student_z = student_test_z(model).set_index(config.ID_COL).loc[template[config.ID_COL]]
    teacher_z = teacher_from_files(teacher_files, template[config.ID_COL])
    print("test corr teacher vs student:",
          {t: round(float(np.corrcoef(teacher_z[t], student_z[t])[0, 1]), 4)
           for t in config.TARGETS})
    paths = []
    for w in weights:
        sub = blend(model, teacher_z, student_z.reset_index(drop=True), w)
        sub.insert(0, config.ID_COL, template[config.ID_COL].to_numpy())
        sub = sub[list(template.columns)]
        assert not sub.isna().any().any() and sub[config.TARGETS].stack().between(0, 1).all()
        path = Path(out_dir) / f"{prefix}{w:g}.csv"
        sub.to_csv(path, index=False)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    """CLI: `fit` or `blend` (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--rows", type=int, default=150_000)
    p_blend = sub.add_parser("blend")
    p_blend.add_argument("--teacher-files", nargs=3, type=Path, required=True)
    p_blend.add_argument("--weights", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    p_blend.add_argument("--out-dir", type=Path, default=config.SUBMISSIONS_DIR)
    args = parser.parse_args(argv)
    if args.cmd == "fit":
        fit(args.rows)
    else:
        for p in write_blends(args.teacher_files, args.weights, args.out_dir):
            print("wrote", p)


if __name__ == "__main__":
    main()
