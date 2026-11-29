# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Factory and stratified train sampling helpers for `EnsembleScorer`.

Wires v6 components (`MetaStack`, `transfer_sent`, `fr_nrc`, `arousal_lex`, `short_speech`)
using choices justified in `docs/V6_EXPERIMENTS.md`, `docs/AROUSAL_RESOURCES.md`, and
`docs/SHORT_SPEECHES.md`. Called by `ensemble_fit.py` to build the unfitted ensemble, and
provides chunked `sample_train` so `x_train.csv` stays within 1-2 GB RAM.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.benchmarks import load_fan, load_warriner
from hparis.ensemble_text import COLUMNS


def build_default(
    chunk_words: int = 50, arousal_peaks: bool = True,
    debias_peaks: bool = True, use_vader: bool = True,
    use_transfer: bool = False, use_meta: bool = False,
    use_transfer_sent: bool = False, transfer_sent_chunk_words: int = 20,
    transfer_sent_replace_en: bool = True, use_fr_nrc: bool = False,
    human_scale: bool = False, emobank_chunk_words: int | None = None,
    arousal_teacher_mix: float = 0.0, use_intensity: bool = False, use_arousal_lex: bool = False,
    use_hansard_lex: bool = False,
    short_speech_mode: str = "eb_cap", short_dedup: bool = True,
    short_cap_mult: float = 1.25, short_cap_power: float = 0.5,
):
    """Ensemble wired with the EmoBank model, the Warriner / FAN tables and VADER.

    Defaults chosen on label-free validity checks (10k sample): VADER is kept for valence only
    (its arousal proxy, 1 - neutral share, tracks speech length, rho 0.38, and anti-predicts
    audience reactions, AUC 0.43), and the combined score is restandardised so the output
    spread matches the reference scale instead of shrinking when components agree.
    `human_scale` expresses outputs on the scale of the human ratings the models learn from
    (EmoBank, rescaled to 0-1) instead of the NRC word-average scale; `use_fr_nrc` adds the
    French NRC reading of the original French text (see hparis.fr_nrc).
    """
    from hparis.arousal_lex import ArousalLexScorer
    from hparis.emobank import MODEL_FILE, human_output_scale
    from hparis.ensemble import EnsembleScorer
    from hparis.fr_nrc import FrenchNRCScorer
    from hparis.hansard_lex import HansardLexScorer
    from hparis.intensity import MODEL_FILE as INTENSITY_FILE
    from hparis.intensity import IntensityScorer
    from hparis.meta import META_MODEL_FILE, MetaStack
    from hparis.transfer import TRANSFER_MODEL_FILE, TransferScorer
    from hparis.transfer_sent import TransferSentenceScorer
    from hparis.vader import VaderScorer

    need_transfer = use_transfer or use_meta
    loaded_transfer = (
        TransferScorer.load(TRANSFER_MODEL_FILE) if (need_transfer or use_transfer_sent) else None
    )
    transfer_sent = (
        TransferSentenceScorer.from_transfer(
            loaded_transfer, chunk_words=transfer_sent_chunk_words,
        )
        if use_transfer_sent
        else None
    )
    return EnsembleScorer(
        emobank_model=joblib.load(MODEL_FILE)["model"],
        warriner=load_warriner(), fan=load_fan(),
        chunk_words=chunk_words, arousal_peaks=arousal_peaks, debias_peaks=debias_peaks,
        vader=VaderScorer() if use_vader else None,
        transfer=loaded_transfer if need_transfer else None,
        transfer_sent=transfer_sent, transfer_sent_replace_en=transfer_sent_replace_en,
        # Drop VADER on arousal: 1 - neutral share tracks length (rho 0.38) & hurts reaction AUC.
        drop={config.TARGETS[1]: ["vader"]}, restandardize=True,
        meta=MetaStack.load(META_MODEL_FILE) if use_meta else None,
        fr_nrc=FrenchNRCScorer() if use_fr_nrc else None,
        output_scale=human_output_scale() if human_scale else {},
        emobank_chunk_words=emobank_chunk_words,
        arousal_teacher_mix=arousal_teacher_mix,
        intensity=IntensityScorer.load(INTENSITY_FILE) if use_intensity else None,
        arousal_lex=ArousalLexScorer() if use_arousal_lex else None,
        hansard_lex=HansardLexScorer() if use_hansard_lex else None,
        short_cfg={
            "mode": short_speech_mode, "dedup": short_dedup,
            "cap_mult": short_cap_mult, "cap_power": short_cap_power,
        },
    )


def sample_train(per_source: int, columns: list[str] | None = None,
                 chunksize: int = 100_000) -> pd.DataFrame:
    """Random sample of `per_source` speeches per parliament, read in chunks.

    The train file is sorted by parliament, so its first rows are not representative.
    """
    path = config.DATA_RAW / f"{config.TRAIN_FILE}.csv"
    rng = np.random.default_rng(config.SEED)
    # 8% per-chunk subsample avoids loading the full sorted train CSV into RAM.
    parts = [chunk.sample(frac=0.08, random_state=int(rng.integers(1 << 31)))
             for chunk in pd.read_csv(path, usecols=columns or COLUMNS, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=config.SEED)
    return df.groupby("source").head(per_source).reset_index(drop=True)
