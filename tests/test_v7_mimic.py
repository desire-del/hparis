# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the v7 EmoBank mimic (hparis.v7_mimic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.columns import REACTION_COLS
from hparis.emobank import DualAxisTextModel, build_model
from hparis.ensemble_text import chunked_model
from hparis.live_predict import main as live_main
from hparis.v7_mimic import EmoBankMimic, check_submission, rating_to_unit

V, A = config.TARGETS
POSITIVE = ["wonderful", "great", "thank", "happy", "excellent"]
NEGATIVE = ["terrible", "awful", "shame", "angry", "disaster"]


def _text_model() -> DualAxisTextModel:
    """Tiny teacher: positive words raise valence, negative words raise arousal."""
    texts = [f"this is {w} news" for w in POSITIVE + NEGATIVE] * 4
    y = np.array([[4.5, 2.5]] * 5 + [[1.5, 4.0]] * 5, dtype=float)
    y = np.vstack([y] * 4)
    model = DualAxisTextModel(build_model(alpha=1.0, min_df_w=1, min_df_c=1),
                              build_model(alpha=1.0, min_df_w=1, min_df_c=1))
    return model.fit(texts, y)


def _speeches(n: int, source: str, seed: int) -> pd.DataFrame:
    """Synthetic speeches whose NRC columns follow the share of positive sentences."""
    rng = np.random.default_rng(seed)
    share = rng.uniform(0.0, 1.0, n)
    texts = []
    for s in share:
        n_pos = round(6 * s)
        words = list(rng.choice(POSITIVE, n_pos)) + list(rng.choice(NEGATIVE, 6 - n_pos))
        texts.append(" ".join(f"This is {w} news." for w in words))
    return pd.DataFrame({
        config.ID_COL: [f"{source}_{i}" for i in range(n)],
        "source": source,
        "date": [f"2020-01-{1 + i % 12:02d}" for i in range(n)],
        config.TEXT_COL: texts,
        "nrc_V_mean": share + rng.normal(0, 0.02, n),
        "nrc_A_mean": 1.0 - share + rng.normal(0, 0.02, n),
        "en_thanks_density": rng.uniform(0, 1, n),
        "native_applause_cue": rng.integers(0, 2, n),
    })


@pytest.fixture(scope="module")
def fitted() -> tuple[EmoBankMimic, pd.DataFrame]:
    """Mimic fitted on synthetic English speeches and calibrated on a mixed set."""
    model = EmoBankMimic(text_model=_text_model())
    model.fit_bridge(_speeches(240, "uk_commons", 0), n_folds=3)
    calib = pd.concat([_speeches(60, "us_congress", 1), _speeches(60, "assemblee", 2)],
                      ignore_index=True)
    model.calibrate(calib, {V: 0.05, A: 0.04})
    return model, calib


def test_teacher_is_sentence_level_on_unit_scale(fitted) -> None:
    """English raw scores equal the word-weighted sentence teacher mapped by (r - 1) / 4."""
    model, calib = fitted
    en = calib[calib["source"] == "us_congress"]
    expected = rating_to_unit(chunked_model(model.text_model, en[config.TEXT_COL], 1))
    raw = model.raw_scores(en)
    np.testing.assert_allclose(raw.to_numpy(), expected.to_numpy())


def test_bridge_is_raw_and_routing_by_language(fitted) -> None:
    """French rows ignore the text; English rows ignore the bridge columns."""
    model, calib = fitted
    changed = calib.copy()
    fr = changed["source"] == "assemblee"
    changed.loc[fr, config.TEXT_COL] = "Totally different words."
    changed.loc[~fr, "nrc_V_mean"] = 0.0
    pd.testing.assert_frame_equal(model.raw_scores(calib), model.raw_scores(changed))
    raw_fr = model.raw_scores(calib[fr])
    direct = model.bridge.models[V].predict(calib.loc[fr, model.bridge._cols_for(V)].to_numpy(np.float32))
    np.testing.assert_allclose(raw_fr[V].to_numpy(), direct)


def test_calibration_keeps_mean_and_sets_pooled_spread(fitted) -> None:
    """On the calibration set the mean is the raw mean and the pooled std is the target."""
    model, calib = fitted
    raw = model.raw_scores(calib)
    pred = model.predict(calib)
    for target, sd in ((V, 0.05), (A, 0.04)):
        assert pred[target].mean() == pytest.approx(raw[target].mean(), abs=1e-9)
        assert pred[target].std() == pytest.approx(sd, rel=1e-6)
    assert ((pred.to_numpy() >= 0.0) & (pred.to_numpy() <= 1.0)).all()


def test_valence_direction_and_no_reaction_inputs(fitted) -> None:
    """Positive speeches get higher valence; reaction cues are never read."""
    model, calib = fitted
    pred = model.predict(calib)
    for source in ("us_congress", "assemblee"):
        part = calib["source"] == source
        assert np.corrcoef(pred.loc[part, V], calib.loc[part, "nrc_V_mean"])[0, 1] > 0.8
    assert not set(REACTION_COLS) & set(model.required_columns())
    assert model.required_columns()[:3] == [config.ID_COL, "source", config.TEXT_COL]


def test_save_load_and_live_predict(fitted, tmp_path) -> None:
    """The saved model runs through `hparis.live_predict` and passes the submission check."""
    model, calib = fitted
    path = tmp_path / "mimic.joblib"
    model.save(path)
    reloaded = EmoBankMimic.load(path)
    pd.testing.assert_frame_equal(reloaded.predict(calib), model.predict(calib))

    csv_path = tmp_path / "x.csv"
    calib.to_csv(csv_path, index=False)
    out = tmp_path / "sub.csv"
    live_main(["--model", str(path), "--input", str(csv_path), "--nrows", "0",
               "--chunksize", "25", "--out", str(out)])
    sub = pd.read_csv(out)
    np.testing.assert_allclose(sub[[V, A]].to_numpy(), model.predict(calib).to_numpy(), atol=1e-12)

    template = tmp_path / "template.csv"
    sub.assign(**{V: 0, A: 0}).to_csv(template, index=False)
    check_submission(out, template)
    sub.iloc[::-1].to_csv(out, index=False)
    with pytest.raises(ValueError):
        check_submission(out, template)


def test_glove_columns_only_on_request() -> None:
    """Provided GloVe columns enter the bridge only with `include_glove=True`."""
    df = _speeches(90, "uk_commons", 3).assign(glove_mean_00=lambda d: d["nrc_V_mean"] * 2.0)
    without = EmoBankMimic(text_model=_text_model()).fit_bridge(df, n_folds=3)
    with_glove = EmoBankMimic(text_model=_text_model()).fit_bridge(df, n_folds=3, include_glove=True)
    assert "glove_mean_00" not in without.required_columns()
    assert "glove_mean_00" in with_glove.required_columns()
    assert with_glove.report["bridge"]["include_glove"] is True


def test_extra_columns_exclude_source_language_surface() -> None:
    """Extra bridge columns: unused en_* and NRC dominance, never length or reactions."""
    from hparis.v7_mimic import extra_bridge_columns

    header = ["en_thanks_density", "en_pronoun_we_density", "nrc_D_max", "nrc_D_mean",
              "log_n_words", "exclamation_density", "native_applause_cue", "glove_mean_00"]
    assert extra_bridge_columns(header) == ["en_pronoun_we_density", "nrc_D_max"]


def test_punctuation_teacher_roundtrip(tmp_path) -> None:
    """A punctuation-enabled DualAxisTextModel pickles cleanly inside EmoBankMimic."""
    texts = [f"this is {w} news" for w in POSITIVE] * 4 + [f"THIS IS {w.upper()}!!" for w in NEGATIVE] * 4
    y = np.array([[4.5, 2.2]] * 20 + [[1.5, 4.3]] * 20, dtype=float)
    teacher = DualAxisTextModel(
        build_model(alpha=1.0, min_df_w=1, min_df_c=1, punctuation=True),
        build_model(alpha=1.0, min_df_w=1, min_df_c=1, punctuation=True),
    ).fit(texts, y)
    mimic = EmoBankMimic(text_model=teacher)
    mimic.fit_bridge(_speeches(120, "uk_commons", 4), n_folds=3)
    calib = _speeches(40, "assemblee", 5)
    mimic.calibrate(calib, {V: 0.05, A: 0.04})
    path = tmp_path / "mimic_punct.joblib"
    mimic.save(path)
    reloaded = EmoBankMimic.load(path)
    pd.testing.assert_frame_equal(reloaded.predict(calib), mimic.predict(calib))
    df = _speeches(90, "uk_commons", 4).assign(en_pronoun_we_density=0.1, nrc_D_max=0.5)
    model = EmoBankMimic(text_model=_text_model()).fit_bridge(df, n_folds=3, extra=True)
    assert {"en_pronoun_we_density", "nrc_D_max"} <= set(model.bridge._cols_for(V))
    assert {"en_pronoun_we_density", "nrc_D_max"} <= set(model.bridge._cols_for(A))
