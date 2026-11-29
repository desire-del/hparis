# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Fit the final ensemble on a stratified sample of train speeches (no label needed).

Kept apart from `ensemble.py` so pickled objects resolve to `hparis.ensemble.EnsembleScorer`
rather than `__main__.EnsembleScorer`. Produces `models/ensemble_v6.joblib` (consumed by
`live_predict.py`) with v6 defaults justified in `docs/METHOD_V6.md` and `docs/BRIDGE_TUNING.md`.

    python -m hparis.ensemble_fit --v6 --bridge-per-source 25000 --out models/ensemble_v6.joblib
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from hparis import config
from hparis.bridge import arousal_bridge_columns, bridge_columns, valence_bridge_columns
from hparis.ensemble import AXIS_NAMES, ENSEMBLE_FILE, FRENCH, build_default, sample_train

EN_SOURCES = ("uk_commons", "us_congress")


def main() -> None:
    """Sample train speeches, fit the ensemble, save it and print its statistics."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-source", type=int, default=10_000)
    p.add_argument("--transfer", action="store_true",
                   help="add the fitted TransferScorer (models/) as a component")
    p.add_argument("--meta", action="store_true",
                   help="attach the fitted MetaStack (models/meta_stack.joblib); implies --transfer")
    p.add_argument("--transfer-sent", action="store_true",
                   help="add sentence/chunk-level TransferSentenceScorer for English speeches")
    p.add_argument("--transfer-sent-chunk-words", type=int, default=20,
                   help="target words per chunk for transfer_sent (1 = one sentence per chunk)")
    p.add_argument("--keep-en-transfer", action="store_true",
                   help="keep discourse-level transfer on EN alongside transfer_sent")
    p.add_argument("--fr-nrc", action="store_true",
                   help="add the French NRC reading of the original French text")
    p.add_argument("--human-scale", action="store_true",
                   help="express outputs on the EmoBank human-rating scale (0-1)")
    p.add_argument("--v5", action="store_true",
                   help="final model: --meta --transfer-sent --fr-nrc --human-scale")
    p.add_argument("--v6", action="store_true",
                   help="v5 + sentence-level EmoBank + French bridge (hparis.bridge)")
    p.add_argument("--arousal-teacher-mix", type=float, default=0.0,
                   help="v6: share of the pure sentence-level EmoBank teacher in English arousal")
    p.add_argument("--arousal-lex", action="store_true",
                   help="add Glasgow + NRC-AIL English arousal norms (hparis.arousal_lex)")
    p.add_argument("--hansard-lex", action="store_true",
                   help="add the Hansard polarity lexicon as an English valence component (hparis.hansard_lex)")
    p.add_argument("--intensity", action="store_true",
                   help="add sentence-level English arousal intensity scorer (models/intensity.joblib)")
    p.add_argument("--no-bridge-axis-cols", action="store_true",
                   help="use all shared bridge columns instead of axis-specific selection")
    p.add_argument("--no-bridge-native", action="store_true",
                   help="exclude non-reaction native_* columns from the bridge")
    p.add_argument("--bridge-domain-weight", action="store_true",
                   help="reweight EN bridge speeches to match FR via EN-vs-FR classifier")
    p.add_argument("--bridge-domain-align", choices=("none", "zscore", "quantile", "coral"),
                   default="none", help="per-language feature alignment before bridge LightGBM")
    p.add_argument("--bridge-per-source", type=int, default=25_000,
                   help="speeches per parliament sampled to fit the French bridge (English used)")
    p.add_argument("--out", type=Path, default=ENSEMBLE_FILE)
    args = p.parse_args()
    if args.v5 or args.v6:
        args.meta = args.transfer_sent = args.fr_nrc = args.human_scale = True
    if args.v6:
        # v6 English arousal: Glasgow + NRC-AIL norms replace the intensity scorer (N8:
        # lower length bias, reaction AUC back above 0.5, better human arousal).
        args.arousal_lex = True

    start = time.perf_counter()
    model = build_default(
        use_transfer=args.transfer or args.meta,
        use_meta=args.meta,
        use_transfer_sent=args.transfer_sent,
        transfer_sent_chunk_words=args.transfer_sent_chunk_words,
        transfer_sent_replace_en=not args.keep_en_transfer,
        use_fr_nrc=args.fr_nrc,
        human_scale=args.human_scale,
        emobank_chunk_words=1 if args.v6 else None,
        arousal_teacher_mix=args.arousal_teacher_mix if args.v6 else 0.0,
        use_intensity=args.intensity,
        use_arousal_lex=args.arousal_lex,
        use_hansard_lex=args.hansard_lex,
    )
    if args.v6:
        model.bridge_other = True  # Italy (no `source`): use the French bridge (N5, IT 12/12)
    df = sample_train(args.per_source, columns=model.required_columns())
    model.fit(df)
    if args.v6:
        header = list(pd.read_csv(config.DATA_RAW / f"{config.TRAIN_FILE}.csv", nrows=0).columns)
        bcols = list(dict.fromkeys(
            bridge_columns(header) + valence_bridge_columns(header) + arousal_bridge_columns(header)
        ))
        # `date` gives the sitting groups of the bridge's out-of-fold fidelity.
        cols = list(dict.fromkeys(model.required_columns() + ["date"] + bcols))
        big = sample_train(args.bridge_per_source, columns=cols)
        model.fit_bridge(
            big[big["source"].isin(EN_SOURCES)],
            big,
            df_fr=big[big["source"].isin(FRENCH)],
            axis_columns=not args.no_bridge_axis_cols,
            include_native=not args.no_bridge_native,
            domain_weight=args.bridge_domain_weight,
            domain_align=args.bridge_domain_align,
        )
        print("bridge fidelity (OOF corr with the English model):",
              {AXIS_NAMES[t]: round(r, 3) for t, r in model.bridge.fidelity.items()})
    config.MODELS_DIR.mkdir(exist_ok=True)
    model.save(args.out)
    for name, stats in model.stats.items():
        print(name, {AXIS_NAMES.get(t, t): tuple(round(v, 3) for v in ms)
                     for t, ms in stats.items()})
    if model.meta is not None:
        print(model.meta.summary())
    print(f"fitted on {len(df)} speeches in {time.perf_counter() - start:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
