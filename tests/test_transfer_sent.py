# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for sentence/chunk-level English transfer (`TransferSentenceScorer`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble import COLUMNS, EnsembleScorer
from hparis.features_extra import EN_TRANSFER_COLS, extract_en_cues
from hparis.features_repro import NRC_CTX_NOLEN_COLS, _split_lexicon, extract_nrc_ctx
from hparis.transfer import RAW_V2_COLS, TransferScorer
from hparis.transfer_sent import TransferSentenceScorer, extract_transfer_v2_fast
from hparis.unsup_predict import needed_columns

TOY_VAD = {
    "happy": (0.90, 0.70, 0.80),
    "joy": (0.85, 0.65, 0.75),
    "angry": (0.15, 0.85, 0.60),
    "sad": (0.20, 0.30, 0.25),
    "calm": (0.55, 0.20, 0.50),
    "very happy": (0.98, 0.88, 0.90),
}


class _DummyEmo:
    """Picklable deterministic stub returning (n, 2) scores for synthetic ensemble tests."""

    def predict(self, s: pd.Series) -> np.ndarray:
        """Return synthetic valence/arousal scores from text length."""
        return np.column_stack([2.5 + 0.02 * s.str.len(), 2.5 + 0.05 * s.str.split().str.len()])


def _fit_toy_transfer(seed: int = 7) -> TransferScorer:
    rng = np.random.default_rng(seed)
    cols = list(dict.fromkeys(NRC_CTX_NOLEN_COLS + EN_TRANSFER_COLS))
    df = pd.DataFrame(rng.normal(0.5, 0.1, size=(120, len(cols))), columns=cols)
    yv = 2.0 + 3.0 * df["nrc_V_mean"].to_numpy() - 1.5 * df["ctx_extreme_negative_fraction"].to_numpy()
    ya = 2.0 + 2.5 * df["nrc_A_mean"].to_numpy() + 1.0 * df["ctx_high_arousal_fraction"].to_numpy()
    return TransferScorer().fit(df, yv + rng.normal(0, 0.03, len(df)), ya + rng.normal(0, 0.03, len(df)))


def test_fast_v2_extractor_matches_reference_exactly():
    """Fast `RAW_V2_COLS` extractor matches `extract_nrc_ctx + extract_en_cues` to machine precision."""
    texts = pd.Series(
        [
            "Very happy joy! I will not agree if you are angry?",
            "Sad calm debate without progress. We shall calm down!",
            "",
            "unmatched tokens only",
            "Why? Is this happy or not very happy?",
            None,
        ],
        index=[10, 20, 30, 40, 50, 60],
    )
    uni, mwe, max_n = _split_lexicon(TOY_VAD)
    fast = extract_transfer_v2_fast(texts, uni, mwe, max_n)
    ref = pd.concat([extract_nrc_ctx(texts, vad=TOY_VAD), extract_en_cues(texts)], axis=1)[RAW_V2_COLS]
    assert list(fast.columns) == RAW_V2_COLS
    assert list(fast.index) == list(texts.index)
    np.testing.assert_allclose(fast.to_numpy(), ref.to_numpy(), rtol=0.0, atol=1e-12)


def test_sentence_transfer_word_weighted_aggregation_and_train_scaler():
    """`cw=1` matches exact word-weighted average of individual sentences and ignores target_scalers."""
    scorer = _fit_toy_transfer(seed=11)
    # Shift target_scalers strongly to verify TransferSentenceScorer ignores speech-level target_scalers
    rng = np.random.default_rng(12)
    shifted = pd.DataFrame(rng.normal(5.0, 0.5, size=(40, len(RAW_V2_COLS))), columns=RAW_V2_COLS)
    scorer.fit_target_scaler(shifted)

    sent_scorer = TransferSentenceScorer.from_transfer(scorer, chunk_words=1, vad=TOY_VAD)
    s1 = "Very happy joy today."
    s2 = "Not angry sad calm debate here now."
    combined = pd.Series([f"{s1} {s2}"], index=[99])
    indiv = sent_scorer.predict_texts(pd.Series([s1, s2]))
    got = sent_scorer.predict_texts(combined)

    w = np.array([len(s1.split()), len(s2.split())], dtype=float)
    for t in config.TARGETS:
        expected = float(np.average(indiv[t].to_numpy(), weights=w))
        assert got.loc[99, t] == pytest.approx(expected, rel=1e-6)


def test_ensemble_transfer_sent_modes_columns_italy_and_roundtrip(tmp_path):
    """Test replace/add EN modes, required_columns guard, Italy fallback, and joblib round-trip."""
    rng = np.random.default_rng(21)
    n = 80
    sources = np.array(["uk_commons", "us_congress", "assemblee", "senat"] * (n // 4))
    en_pool = [
        "Happy joy today! Calm debate.",
        "Angry sad conflict. Not happy at all!",
        "Calm session. We will agree.",
        "Very happy progress! Why angry?",
    ]
    fr_pool = ["joie calme", "crise majeure", "debat calme ici", "joie et debat"]
    texts = [
        en_pool[i % len(en_pool)] if s in {"uk_commons", "us_congress"} else fr_pool[i % len(fr_pool)]
        for i, s in enumerate(sources)
    ]
    df = pd.DataFrame(rng.normal(0.5, 0.08, size=(n, len(RAW_V2_COLS))), columns=RAW_V2_COLS)
    df[config.ID_COL] = np.arange(n)
    df[config.TEXT_COL] = texts
    df["source"] = sources
    df["nrc_hit_count_log"] = np.log1p(rng.integers(3, 30, n))

    tr = _fit_toy_transfer(seed=22)
    tr_sent = TransferSentenceScorer.from_transfer(tr, chunk_words=20, vad=TOY_VAD)
    norms = pd.DataFrame({"valence": [7.5, 2.5], "arousal": [6.5, 7.0]}, index=["happy", "angry"])
    lex = LexiconScorer(norms, "toy")

    # 1. Replace mode (default): EN uses transfer_sent, FR uses transfer
    ens = EnsembleScorer(
        emobank_model=_DummyEmo(),
        warriner=lex,
        fan=lex,
        arousal_peaks=False,
        transfer=tr,
        transfer_sent=tr_sent,
        transfer_sent_replace_en=True,
    ).fit(df)
    assert set(RAW_V2_COLS).issubset(needed_columns("ensemble", ens))
    comps = ens.components(df)
    en = df["source"].isin(["uk_commons", "us_congress"])
    fr = ~en
    assert comps["transfer_sent"].loc[en].notna().all().all()
    assert comps["transfer_sent"].loc[fr].isna().all().all()
    assert comps["transfer"].loc[en].isna().all().all()
    assert comps["transfer"].loc[fr].notna().all().all()

    # Missing transfer column must still raise loudly
    with pytest.raises(ValueError, match="nrc_V_q10"):
        ens.predict(df.drop(columns=["nrc_V_q10"]))

    # Italy (no `source` column): transfer_sent is NaN, discourse transfer predicts all rows
    italy = df.drop(columns=["source"])
    ic = ens.components(italy)
    assert ic["transfer_sent"].isna().all().all()
    assert ic["transfer"].notna().all().all()
    assert ens.predict(italy).notna().all().all()

    # Save / load round-trip reproduces identical predictions
    path = tmp_path / "ens_sent.joblib"
    ens.save(path)
    loaded = EnsembleScorer.load(path)
    pd.testing.assert_frame_equal(ens.predict(df), loaded.predict(df))

    # 2. Additive mode (`transfer_sent_replace_en=False`): EN has both components
    ens_add = EnsembleScorer(
        emobank_model=_DummyEmo(),
        warriner=lex,
        fan=lex,
        arousal_peaks=False,
        transfer=tr,
        transfer_sent=tr_sent,
        transfer_sent_replace_en=False,
    ).fit(df)
    c_add = ens_add.components(df)
    assert c_add["transfer"].loc[en].notna().all().all()
    assert c_add["transfer_sent"].loc[en].notna().all().all()

    # 3. `transfer_sent` alone (`transfer=None`) needs only base COLUMNS
    ens_only_sent = EnsembleScorer(
        emobank_model=_DummyEmo(),
        warriner=lex,
        fan=lex,
        arousal_peaks=False,
        transfer=None,
        transfer_sent=tr_sent,
    )
    assert ens_only_sent.required_columns() == COLUMNS
    ens_only_sent.fit(df[COLUMNS])
    assert ens_only_sent.predict(df[COLUMNS]).notna().all().all()
