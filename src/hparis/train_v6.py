# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""End-to-end v6 training pipeline in a single reproducible command.

Chains the four v6 training stages in-process (no subprocesses):
``emobank`` -> ``transfer_fit`` -> ``meta_fit --shrink 0.01`` -> ``ensemble_fit --v6``.

    python -m hparis.train_v6
    python -m hparis.train_v6 --quick --out models/v6_quick.joblib
"""
from __future__ import annotations

import argparse
import contextlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import (
    arousal_lex,
    benchmarks,
    config,
    emobank,
    ensemble,
    ensemble_build,
    fr_nrc,
    meta_fit,
    transfer,
    transfer_fit,
    vader,
)
from hparis.bridge import arousal_bridge_columns, bridge_columns, valence_bridge_columns
from hparis.ensemble_fit import EN_SOURCES
from hparis.ensemble_text import AXIS_NAMES, FRENCH
from hparis.features_repro import DEFAULT_NRC_VERSION, NRC_VAD_FILES, load_nrc_vad
from hparis.meta import MetaStack
from hparis.transfer import DEFAULT_FEATURE_PRESET, FEATURE_PRESETS, TransferScorer

ResourceSpec = tuple[str, Path, str, str]


def required_resources() -> list[ResourceSpec]:
    """Return ``(name, path, version, official_source)`` for all external v6 inputs."""
    vader_dir = vader.NLTK_DIR / "sentiment" / "vader_lexicon"
    vader_path = vader_dir if vader_dir.exists() else vader.NLTK_DIR / "sentiment" / "vader_lexicon.zip"
    return [
        ("emobank", emobank.EMOBANK_FILE, "1.0 (Buechel & Hahn 2017)", "https://github.com/JULIELab/EmoBank"),
        ("parlasent_train", benchmarks.PARLASENT_FILES[0], "EN (Mochtak et al. 2024)", "https://huggingface.co/datasets/clarinsi/ParlaSent"),
        ("parlasent_test", benchmarks.PARLASENT_FILES[1], "EN test (Mochtak et al. 2024)", "https://huggingface.co/datasets/clarinsi/ParlaSent"),
        ("nrc_vad", NRC_VAD_FILES[DEFAULT_NRC_VERSION], DEFAULT_NRC_VERSION, "https://saifmohammad.com/WebPages/nrc-vad.html"),
        ("fr_nrc", fr_nrc.FR_NRC_FILE, "v1 FR (Mohammad 2018)", "https://saifmohammad.com/WebPages/nrc-vad.html"),
        ("warriner", benchmarks.WARRINER_FILE, "2013 (Warriner et al.)", "https://crr.ugent.be/archives/1003"),
        ("fan", benchmarks.FAN_FILE, "2014 (Monnier & Syssau)", "Monnier & Syssau (2014), Behavior Research Methods"),
        ("glasgow", arousal_lex.GLASGOW_FILE, "2019 CC BY 4.0 (Scott et al.)", "Scott et al. (2019), Behavior Research Methods"),
        ("nrc_ail", arousal_lex.NRC_AIL_FILE, "v1 (Mohammad 2018)", "https://saifmohammad.com/WebPages/AffectIntensity.htm"),
        ("vader_lexicon", vader_path, "NLTK vader_lexicon (Hutto & Gilbert 2014)", "nltk.download('vader_lexicon', download_dir='data/external/nltk_data')"),
    ]


def check_external_resources(specs: list[ResourceSpec] | None = None) -> dict[str, dict]:
    """Verify every external resource exists; raise FileNotFoundError with official sources."""
    specs = required_resources() if specs is None else specs
    missing = [f"  - {n}: {p} (source officielle : {s})" for n, p, _, s in specs if not p.exists()]
    if missing:
        raise FileNotFoundError("Ressources externes manquantes pour entrainer la v6 :\n" + "\n".join(missing))
    return {n: {"version": v, "path": str(p)} for n, p, v, _ in specs}


def _sample_contest_for_ensemble(per_source: int, columns: list[str], quick: bool) -> pd.DataFrame:
    """Sample contest speeches (fast sample_x_test in quick mode, full train otherwise)."""
    sample_path = config.DATA_RAW / "sample_x_test.csv"
    if quick and sample_path.exists():
        df = pd.read_csv(sample_path, usecols=columns)
        return df.sample(frac=1.0, random_state=config.SEED).groupby("source", group_keys=False).head(per_source).reset_index(drop=True)
    return ensemble_build.sample_train(per_source, columns=columns)


@contextlib.contextmanager
def _patched_model_paths(emo_path: Path, tr_path: Path, meta_path: Path, quick: bool):
    """Temporarily redirect intermediate model paths (and dataset loaders in quick mode)."""
    from hparis import meta as meta_mod

    orig = (
        emobank.MODEL_FILE, transfer.TRANSFER_MODEL_FILE, meta_mod.META_MODEL_FILE,
        meta_fit.EMO_FILE, meta_fit.TRANSFER_MODEL_FILE, meta_fit.load_emobank, meta_fit.load_parlasent,
    )
    emobank.MODEL_FILE, transfer.TRANSFER_MODEL_FILE, meta_mod.META_MODEL_FILE = emo_path, tr_path, meta_path
    meta_fit.EMO_FILE, meta_fit.TRANSFER_MODEL_FILE = emo_path, tr_path
    if quick:
        eb_q = emobank.load_emobank().groupby("split", group_keys=False).head(120).reset_index(drop=True)
        ps_q = benchmarks.load_parlasent().head(150).reset_index(drop=True)
        meta_fit.load_emobank = lambda path=emobank.EMOBANK_FILE: eb_q.copy()
        meta_fit.load_parlasent = lambda paths=benchmarks.PARLASENT_FILES: ps_q.copy()
    try:
        yield
    finally:
        (
            emobank.MODEL_FILE, transfer.TRANSFER_MODEL_FILE, meta_mod.META_MODEL_FILE,
            meta_fit.EMO_FILE, meta_fit.TRANSFER_MODEL_FILE, meta_fit.load_emobank, meta_fit.load_parlasent,
        ) = orig


def _run_step(name: str, fn) -> float:
    """Execute one training stage, print elapsed time, and return duration in seconds."""
    t0 = time.perf_counter()
    print(f"[train_v6] starting {name}...")
    fn()
    dt = time.perf_counter() - t0
    print(f"[train_v6] finished {name} in {dt:.2f}s")
    return round(dt, 3)


def train_v6_pipeline(out_path: Path = ensemble.ENSEMBLE_FILE, quick: bool = False, seed: int = config.SEED) -> dict:
    """Run all four v6 training stages in-process and write the model and MANIFEST.json."""
    np.random.seed(seed)
    t_all = time.perf_counter()
    resources = check_external_resources()
    durations: dict[str, float] = {}
    bridge_fidelity: dict[str, float] = {}

    tmp_ctx = tempfile.TemporaryDirectory() if quick else contextlib.nullcontext()
    with tmp_ctx as tmp_dir:
        base_dir = Path(tmp_dir) if quick else config.MODELS_DIR
        base_dir.mkdir(parents=True, exist_ok=True)
        emo_path, tr_path, meta_path = base_dir / "emobank_tfidf.joblib", base_dir / "transfer.joblib", base_dir / "meta_stack.joblib"

        with _patched_model_paths(emo_path, tr_path, meta_path, quick=quick):
            def step_emobank() -> None:
                df_eb = emobank.load_emobank()
                if quick:
                    df_eb = df_eb.groupby("split", group_keys=False).head(120).reset_index(drop=True)
                emo_model, report = emobank.tune_and_evaluate(df_eb)
                joblib.dump({"model": emo_model, "report": report}, emo_path)

            def step_transfer() -> None:
                cols = list(FEATURE_PRESETS[DEFAULT_FEATURE_PRESET])
                vad = load_nrc_vad(version=DEFAULT_NRC_VERSION)
                eb, ps = emobank.load_emobank(), benchmarks.load_parlasent()
                if quick:
                    eb = eb.groupby("split", group_keys=False).head(120).reset_index(drop=True)
                    ps = ps.head(150).reset_index(drop=True)
                x_eb = transfer_fit.extract_transfer_features(eb["text"], vad)
                x_ps = transfer_fit.extract_transfer_features(ps["sentence"], vad)
                make_tr = lambda: TransferScorer(feature_cols=cols, lexicon_version=DEFAULT_NRC_VERSION)
                if not quick:
                    transfer_fit.evaluate_human_benchmarks(eb, x_eb, ps, x_ps, vad, make_tr, True)
                tr_mask = eb["split"].isin(["train", "dev"]).to_numpy()
                scorer = transfer_fit.fit_transfer_multiscale(
                    make_tr(), eb.loc[tr_mask], x_eb.loc[tr_mask], ps, x_ps, vad,
                    use_pseudo=True, n_ps_pseudo=40 if quick else 1500,
                )
                scorer.save(tr_path)

            def step_meta() -> None:
                bundle = meta_fit.build_human_oof_dataset(seed=seed, emobank_chunk_words=1, transfer_sent_chunk_words=20)
                make_meta = lambda: MetaStack(mode="simplex_ridge", shrink=0.01, alpha=100.0, fan_weight=0.0)
                if not quick:
                    meta_fit.evaluate_meta(bundle, make_meta, use_pseudo=True)
                fitted, _ = meta_fit._fit_fold_meta(bundle, make_meta, True, None, "transfer_sent")
                fitted.save(meta_path)

            def step_ensemble() -> None:
                model = ensemble_build.build_default(
                    use_transfer=True, use_meta=True, use_transfer_sent=True,
                    transfer_sent_chunk_words=20, transfer_sent_replace_en=True,
                    use_fr_nrc=True, human_scale=True, emobank_chunk_words=1,
                    arousal_teacher_mix=0.0, use_intensity=False, use_arousal_lex=True,
                )
                model.bridge_other = True
                df = _sample_contest_for_ensemble(200 if quick else 10_000, model.required_columns(), quick=quick)
                model.fit(df)
                sample_csv = config.DATA_RAW / "sample_x_test.csv"
                src_csv = sample_csv if quick and sample_csv.exists() else config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
                header = list(pd.read_csv(src_csv, nrows=0).columns)
                bcols = list(dict.fromkeys(bridge_columns(header) + valence_bridge_columns(header) + arousal_bridge_columns(header)))
                cols = list(dict.fromkeys(model.required_columns() + ["date"] + bcols))
                big = _sample_contest_for_ensemble(300 if quick else 25_000, cols, quick=quick)
                model.fit_bridge(
                    big[big["source"].isin(EN_SOURCES)], big,
                    df_fr=big[big["source"].isin(FRENCH)], axis_columns=True, include_native=True,
                )
                bridge_fidelity.update({AXIS_NAMES[t]: round(float(r), 4) for t, r in model.bridge.fidelity.items()})
                out_path.parent.mkdir(parents=True, exist_ok=True)
                model.save(out_path)

            durations["emobank"] = _run_step("emobank", step_emobank)
            durations["transfer_fit"] = _run_step("transfer_fit", step_transfer)
            durations["meta_fit"] = _run_step("meta_fit", step_meta)
            durations["ensemble_fit"] = _run_step("ensemble_fit", step_ensemble)

    total_s = round(time.perf_counter() - t_all, 3)
    manifest = {
        "date": datetime.now(timezone.utc).isoformat(), "seed": seed, "quick": quick,
        "model_path": str(out_path), "resources": resources,
        "bridge_fidelity": bridge_fidelity, "step_durations_s": durations, "total_duration_s": total_s,
    }
    manifest_path = out_path.parent / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[train_v6] done in {total_s:.2f}s -> {out_path} (manifest: {manifest_path})")
    return manifest


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for end-to-end v6 training."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="use small subsets for a fast end-to-end smoke test")
    p.add_argument("--out", type=Path, default=ensemble.ENSEMBLE_FILE, help="output path for the fitted ensemble (.joblib)")
    p.add_argument("--seed", type=int, default=config.SEED, help="random seed")
    args = p.parse_args(argv)
    train_v6_pipeline(out_path=args.out, quick=args.quick, seed=args.seed)


if __name__ == "__main__":
    main()
