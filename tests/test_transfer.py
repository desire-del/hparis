# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for NRC/CTX/EN feature reproduction and TransferScorer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble import EnsembleScorer
from hparis.features_extra import (
    EN_TRANSFER_COLS,
    IX_COLS,
    add_interaction_features,
    build_emobank_pseudo,
    build_parlasent_pseudo,
    extract_en_cues,
)
from hparis.features_repro import (
    CTX_COLS,
    NRC_COLS,
    NRC_CTX_NOLEN_COLS,
    extract_nrc_ctx,
    load_nrc_vad,
)
from hparis.transfer import RAW_V2_COLS, TransferScorer

TOY_VAD = {
    "happy": (0.90, 0.70, 0.80),
    "joy": (0.85, 0.65, 0.75),
    "angry": (0.15, 0.85, 0.60),
    "sad": (0.20, 0.30, 0.25),
    "calm": (0.55, 0.20, 0.50),
    "very happy": (0.98, 0.88, 0.90),
}


def test_load_nrc_vad_v1_and_v21_formats(tmp_path):
    """v1 (no header, 0..1) and v2.1 (header, -1..1 rescaled via (x+1)/2) load cleanly."""
    v1_path = tmp_path / "v1.txt"
    v1_path.write_text("happy\t0.90\t0.70\t0.80\nsad\t0.20\t0.30\t0.25\n", encoding="utf-8")
    assert load_nrc_vad(path=v1_path)["happy"] == pytest.approx((0.90, 0.70, 0.80))

    v2_path = tmp_path / "v21.txt"
    v2_path.write_text(
        "term\tvalence\tarousal\tdominance\nhappy\t0.80\t0.40\t0.60\na good\t0.60\t-0.20\t0.20\n",
        encoding="utf-8",
    )
    v2 = load_nrc_vad(path=v2_path)
    assert v2["happy"] == pytest.approx((0.90, 0.70, 0.80))
    assert v2["a good"] == pytest.approx((0.80, 0.40, 0.60))

    with pytest.raises(ValueError):
        load_nrc_vad(version="unknown_v99")


def test_extract_nrc_ctx_columns_mwe_and_fallbacks():
    """Exact counts, MWE greedy token alignment, scopes, punct context and empty fallback."""
    texts = pd.Series(["very happy joy! not angry? sad happy", "", "unmatched tokens only"], index=[10, 20, 30])
    out = extract_nrc_ctx(texts, vad=TOY_VAD)

    assert list(out.columns) == NRC_COLS + CTX_COLS
    assert list(out.index) == [10, 20, 30]
    assert np.isfinite(out.to_numpy()).all()
    assert out.loc[10, "nrc_hit_count_log"] == pytest.approx(np.log1p(6))
    assert out.loc[10, "nrc_word_coverage"] == pytest.approx(6 / 7)
    assert out.loc[10, "nrc_V_mean"] == pytest.approx(np.mean([0.98, 0.98, 0.85, 0.15, 0.20, 0.90]))
    assert out.loc[10, "nrc_A_max"] == pytest.approx(0.88)
    assert out.loc[10, "ctx_before_exclamation_arousal_mean"] == pytest.approx(np.mean([0.88, 0.88, 0.65]))
    assert out.loc[10, "ctx_after_question_valence_mean"] == pytest.approx(np.mean([0.20, 0.90]))

    for idx in (20, 30):
        assert out.loc[idx, "nrc_V_mean"] == pytest.approx(0.5)
        assert out.loc[idx, "nrc_A_std"] == pytest.approx(0.0)


def test_extract_en_cues_interactions_and_pseudo_speeches():
    """Family G cues, NRC/CTX interactions and word-weighted pseudo-speeches behave as expected."""
    texts = pd.Series(["I will not agree if we lose?", "You and my team win"], index=[1, 2])
    cues = extract_en_cues(texts)
    assert list(cues.columns) == EN_TRANSFER_COLS
    assert cues.loc[1, "en_pronoun_i_density"] == pytest.approx(1 / 7)
    assert cues.loc[1, "en_negation_density"] == pytest.approx(1 / 7)
    assert cues.loc[1, "en_question_last_quarter"] == pytest.approx(1.0)
    assert cues.loc[2, "en_question_last_quarter"] == pytest.approx(0.0)

    nrc = extract_nrc_ctx(texts, vad=TOY_VAD)
    enriched = add_interaction_features(nrc)
    assert all(c in enriched.columns for c in IX_COLS)
    assert np.isfinite(enriched[IX_COLS].to_numpy()).all()

    eb_toy = pd.DataFrame({
        "id": [f"doc1_{i * 10}_{i * 10 + 9}" for i in range(6)],
        "text": ["one two"] * 3 + ["three four five six"] * 3,
        "V": [2.0, 2.0, 2.0, 4.0, 4.0, 4.0],
        "A": [2.5, 2.5, 2.5, 3.5, 3.5, 3.5],
    })
    peb = build_emobank_pseudo(eb_toy, seed=0)
    assert len(peb) >= 1
    assert ((peb["V"] >= 2.0) & (peb["V"] <= 4.0)).all()

    ps_toy = pd.DataFrame({
        "sentence": [f"parliamentary sentence {i} with words" for i in range(10)],
        "valence_ord": [0, 1, 2, 0, 1, 2, 0, 1, 2, 1],
        "valence_6": [0.0, 2.5, 5.0, np.nan, np.nan, 4.0, 1.0, 2.0, 5.0, np.nan],
    })
    pps = build_parlasent_pseudo(ps_toy, n_speeches=12, seed=0)
    assert len(pps) == 12
    assert np.isfinite(pps["val_target"].to_numpy()).all()


def _synthetic_feature_frame(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = list(dict.fromkeys(NRC_CTX_NOLEN_COLS + EN_TRANSFER_COLS))
    df = pd.DataFrame(rng.normal(0.5, 0.1, size=(n, len(cols))), columns=cols)
    yv = 2.0 + 3.0 * df["nrc_V_mean"].to_numpy() - 1.5 * df["ctx_extreme_negative_fraction"].to_numpy()
    ya = 2.0 + 2.5 * df["nrc_A_mean"].to_numpy() + 1.0 * df["ctx_high_arousal_fraction"].to_numpy()
    return df, yv + rng.normal(0, 0.05, n), ya + rng.normal(0, 0.05, n)


def test_transfer_scorer_fit_predict_save_load(tmp_path):
    """Default hybrid TransferScorer fits, aligns target domain, and round-trips via joblib."""
    x_eb, yv, ya = _synthetic_feature_frame(160, seed=1)
    x_ps, yv_ps, _ = _synthetic_feature_frame(80, seed=2)

    scorer = TransferScorer().fit(x_eb, yv, ya, x_ps, yv_ps)
    assert scorer.lexicon_version == "v2.1"
    assert scorer.feature_cols == RAW_V2_COLS
    pred_raw = scorer.predict(x_eb)
    assert list(pred_raw.columns) == config.TARGETS
    assert pred_raw.shape == (len(x_eb), 2)
    assert np.corrcoef(pred_raw[config.TARGETS[0]], yv)[0, 1] > 0.90
    assert np.corrcoef(pred_raw[config.TARGETS[1]], ya)[0, 1] > 0.90

    x_shifted = x_eb * 0.7 + 0.15
    scorer.fit_target_scaler(x_shifted)
    assert scorer.target_scaler is not None
    pred_aligned = scorer.predict(x_shifted)
    assert np.corrcoef(pred_aligned[config.TARGETS[0]], yv)[0, 1] > 0.90

    path = tmp_path / "transfer.joblib"
    scorer.save(path)
    loaded = TransferScorer.load(path)
    pd.testing.assert_frame_equal(pred_aligned, loaded.predict(x_shifted))


def test_ensemble_optional_transfer_component():
    """EnsembleScorer stays unchanged when transfer=None and integrates it when provided."""
    x_eb, yv, ya = _synthetic_feature_frame(120, seed=3)
    transfer = TransferScorer().fit(x_eb, yv, ya)

    df = x_eb.copy()
    df[config.ID_COL] = np.arange(len(df))
    df[config.TEXT_COL] = ["happy calm speech"] * 60 + ["angry sad speech"] * 60
    df["source"] = ["uk_commons"] * 60 + ["assemblee"] * 60
    df["nrc_hit_count_log"] = np.log1p(10.0)
    df["nrc_word_coverage"] = 0.5
    df["nrc_V_std"] = 0.15
    df["nrc_A_std"] = 0.15

    norms = pd.DataFrame({"valence": [7.0, 3.0], "arousal": [6.0, 7.0]}, index=["happy", "angry"])
    lex = LexiconScorer(norms, "toy")

    class _DummyEmo:
        def predict(self, texts):
            return np.full((len(texts), 2), [3.0, 3.0])

    base = EnsembleScorer(emobank_model=_DummyEmo(), warriner=lex, fan=lex, arousal_peaks=False)
    base.fit(df)
    assert "transfer" not in base.components(df)
    p_base = base.predict(df)

    with_tr = EnsembleScorer(
        emobank_model=_DummyEmo(), warriner=lex, fan=lex, arousal_peaks=False, transfer=transfer,
    )
    with_tr.fit(df)
    assert "transfer" in with_tr.components(df)
    assert with_tr.transfer.target_scaler is not None
    p_tr = with_tr.predict(df)
    assert p_tr.shape == p_base.shape
    assert np.isfinite(p_tr.to_numpy()).all()
    assert not np.allclose(p_tr.to_numpy(), p_base.to_numpy())
