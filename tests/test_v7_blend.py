# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic tests for the reproducible v7 blend (hparis.v7_blend)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.live_predict import load_model
from hparis.live_predict import main as live_main
from hparis.v7_blend import V7Blend

V, A = config.TARGETS


@dataclass
class _DummyScorer:
    """Minimal scorer returning linear functions of two input columns."""

    cols: list[str]
    v_col: str
    a_col: str
    scale: float = 1.0

    def required_columns(self) -> list[str]:
        return list(self.cols)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                V: np.clip(self.scale * df[self.v_col].to_numpy(dtype=float), 0.0, 1.0),
                A: np.clip(self.scale * df[self.a_col].to_numpy(dtype=float), 0.0, 1.0),
            },
            index=df.index,
        )


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            config.ID_COL: ["id_0", "id_1", "id_2", "id_3"],
            "source": ["uk_commons", "us_congress", "assemblee", "senat"],
            "x1": [0.2, 0.8, 0.4, 0.6],
            "x2": [0.3, 0.7, 0.5, 0.5],
            "y1": [0.1, 0.9, 0.2, 0.8],
            "y2": [0.4, 0.6, 0.3, 0.7],
            "unused": [1.0, 2.0, 3.0, 4.0],
            "log_n_words": [3.0, 5.0, 2.0, 4.0],
        }
    )


def _sample_blend(length_weight: dict[str, float] | None = None) -> V7Blend:
    models = {
        "m1": _DummyScorer(["id", "source", "x1", "y1"], "x1", "y1"),
        "m2": _DummyScorer(["id", "source", "x2", "y2"], "x2", "y2"),
        "m3": _DummyScorer(["id", "unused"], "unused", "unused"),
    }
    return V7Blend(
        models=models,
        weights={V: {"m1": 0.5, "m2": 0.5, "m3": 0.0}, A: {"m1": 0.25, "m2": 0.75}},
        ref_stats={
            V: {"m1": (0.5, 0.2), "m2": (0.5, 0.1)},
            A: {"m1": (0.5, 0.2), "m2": (0.5, 0.1)},
        },
        output_scale={V: (0.5, 0.1), A: (0.5, 0.08)},
        z_std={V: 0.9, A: 0.8},
        length_weight=length_weight or {V: 0.0, A: 0.0},
        length_stats={"en": (4.0, 1.0), "fr": (3.0, 1.0)},
    )


def test_required_columns_union_and_active_only() -> None:
    """Only active models contribute columns; `log_n_words` is added only if weighted."""
    blend = _sample_blend()
    assert blend.active_models() == ["m1", "m2"]
    assert blend.required_columns() == ["id", "source", "x1", "y1", "x2", "y2"]
    assert "unused" not in blend.required_columns()

    blend_len = _sample_blend(length_weight={V: 0.0, A: 0.1})
    assert "log_n_words" in blend_len.required_columns()


def test_blend_math_and_clipping() -> None:
    """Predictions match manual standardisation, z_std scaling, rescaling and [0, 1] clip."""
    df = _sample_df()
    blend = _sample_blend()
    pred = blend.predict(df)
    assert list(pred.columns) == [V, A]

    zv = (0.5 * ((df["x1"] - 0.5) / 0.2) + 0.5 * ((df["x2"] - 0.5) / 0.1)) / 0.9
    expected_v = np.clip(0.5 + 0.1 * zv, 0.0, 1.0)
    np.testing.assert_allclose(pred[V].to_numpy(), expected_v.to_numpy())

    za = (0.25 * ((df["y1"] - 0.5) / 0.2) + 0.75 * ((df["y2"] - 0.5) / 0.1)) / 0.8
    expected_a = np.clip(0.5 + 0.08 * za, 0.0, 1.0)
    np.testing.assert_allclose(pred[A].to_numpy(), expected_a.to_numpy())


def test_length_adjustment_by_language() -> None:
    """Per-language standardised `log_n_words` shifts only the weighted axis."""
    df = _sample_df()
    base = _sample_blend().predict(df)
    shifted = _sample_blend(length_weight={V: 0.0, A: 0.5}).predict(df)

    pd.testing.assert_series_equal(shifted[V], base[V])
    # Rows 0, 2 have log_n_words = mean - 1*std; rows 1, 3 have mean + 1*std.
    expected_delta = np.array([-0.5, 0.5, -0.5, 0.5]) * 0.08
    np.testing.assert_allclose(shifted[A].to_numpy() - base[A].to_numpy(), expected_delta)


def test_save_load_and_live_predict(tmp_path) -> None:
    """Saved `V7Blend` reloads cleanly and works with `hparis.live_predict`."""
    df = _sample_df()
    blend = _sample_blend()
    model_path = tmp_path / "v7_blend.joblib"
    blend.save(model_path)

    reloaded = V7Blend.load(model_path)
    pd.testing.assert_frame_equal(reloaded.predict(df), blend.predict(df))
    assert isinstance(load_model(model_path), V7Blend)

    csv_path = tmp_path / "x.csv"
    out_path = tmp_path / "sub.csv"
    df.to_csv(csv_path, index=False)
    live_main(["--model", str(model_path), "--input", str(csv_path), "--nrows", "4", "--out", str(out_path)])
    sub = pd.read_csv(out_path)
    assert list(sub.columns) == [config.ID_COL, V, A]
    np.testing.assert_allclose(sub[V].to_numpy(), blend.predict(df)[V].to_numpy())
    np.testing.assert_allclose(sub[A].to_numpy(), blend.predict(df)[A].to_numpy())


def test_zero_active_models_raises() -> None:
    """Predicting with no active component models raises ValueError."""
    blend = _sample_blend()
    blend.weights = {V: {"m1": 0.0}, A: {"m2": 0.0}}
    with pytest.raises(ValueError, match="no active"):
        blend.predict(_sample_df())


# --- Per-language presets -----------------------------------------------------------


def _preset_data(n: int = 400, seed: int = 42) -> tuple[pd.DataFrame, dict[str, _DummyScorer]]:
    """Synthetic speeches in four parliaments and three noisy scorers of one latent axis."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    source = np.array(["uk_commons", "us_congress", "assemblee", "senat"] * (n // 4))
    shift = np.where(np.isin(source, ["assemblee", "senat"]), 0.05, 0.0)  # language level
    df = pd.DataFrame({config.ID_COL: np.arange(n), "source": source})
    for k, name in enumerate(("v5", "v6", "mimic")):
        noise = rng.normal(scale=0.3 + 0.1 * k, size=(2, n))
        df[f"{name}_v"] = np.clip(0.5 + 0.08 * (latent + noise[0]) + shift, 0.0, 1.0)
        df[f"{name}_a"] = np.clip(0.5 + 0.06 * (latent + noise[1]) - shift, 0.0, 1.0)
    models = {name: _DummyScorer([config.ID_COL, f"{name}_v", f"{name}_a"],
                                 f"{name}_v", f"{name}_a") for name in ("v5", "v6", "mimic")}
    return df, models


def _offline_recipe(df: pd.DataFrame, models: dict, preset: str) -> pd.DataFrame:
    """Full-set recipe the presets must reproduce (z-scores computed on the frame itself)."""
    from hparis.blend_rule import blend_by_language, language_of

    preds = {name: m.predict(df) for name, m in models.items()}
    z = lambda x: (x - x.mean()) / x.std()
    valence = blend_by_language(
        pd.DataFrame({"ensemble": preds["v5"][V], "mimic": preds["mimic"][V]}),
        language_of(df["source"]))
    if preset == "s13":
        arousal = 0.513 + 0.067 * z((z(preds["v6"][A]) + z(preds["mimic"][A])) / 2.0)
    else:
        arousal = 0.513 + 0.067 * z(preds["mimic"][A])
    return pd.DataFrame({V: valence, A: arousal.clip(0.0, 1.0)})


@pytest.mark.parametrize("preset", ["s13", "s14"])
def test_preset_matches_offline_recipe_on_full_set_and_subsets(preset: str) -> None:
    """Stored statistics reproduce the full-set recipe, also when predicting a subset."""
    from hparis.ensemble_text import _language
    from hparis.v7_blend import preset_blend, reference_statistics

    df, models = _preset_data()
    preds = {name: m.predict(df) for name, m in models.items()}
    stats = reference_statistics(preset, preds, _language(df))
    blend = preset_blend(preset, models, stats=stats)
    expected = _offline_recipe(df, models, preset)

    full = blend.predict(df)
    np.testing.assert_allclose(full.to_numpy(), expected.to_numpy(), atol=1e-12)
    subset = df.iloc[::7]  # a live run sees only some rows: scores must not move
    np.testing.assert_allclose(blend.predict(subset).to_numpy(),
                               expected.loc[subset.index].to_numpy(), atol=1e-12)


def test_preset_components_and_columns() -> None:
    """s14 does not load v6; per-language blending requires the `source` column."""
    from hparis.v7_blend import preset_blend

    _, models = _preset_data(n=8)
    s13 = preset_blend("s13", models)
    s14 = preset_blend("s14", models)
    assert sorted(s13.models) == ["mimic", "v5", "v6"]
    assert sorted(s14.models) == ["mimic", "v5"]
    assert "source" in s14.required_columns()
    assert "v6_v" not in s14.required_columns()


def test_language_weights_and_pooled_fallback() -> None:
    """Each language uses its own weights and moments; other rows use the pooled blend."""
    df = pd.DataFrame({config.ID_COL: [0, 1, 2], "source": ["uk_commons", "senat", "italy"],
                       "x1": [0.6, 0.6, 0.6], "x2": [0.4, 0.4, 0.4],
                       "y1": [0.5] * 3, "y2": [0.5] * 3})
    models = {"m1": _DummyScorer([config.ID_COL, "x1", "y1"], "x1", "y1"),
              "m2": _DummyScorer([config.ID_COL, "x2", "y2"], "x2", "y2")}
    blend = V7Blend(
        models=models,
        weights={V: {"m1": 1.0, "m2": 1.0}, A: {"m1": 1.0}},
        ref_stats={V: {"m1": (0.5, 0.1), "m2": (0.5, 0.1)}, A: {"m1": (0.5, 0.1)}},
        output_scale={V: (0.5, 0.1), A: (0.5, 0.1)},
        z_std={V: 2.0, A: 1.0},
        lang_weights={V: {"en": {"m1": 1.0}, "fr": {"m1": 2.0, "m2": 1.0}}},
        lang_ref_stats={V: {"en": {"m1": (0.4, 0.2)},
                            "fr": {"m1": (0.5, 0.1), "m2": (0.5, 0.1)}}},
        lang_z_std={V: {"en": 1.0, "fr": 2.0}},
    )
    pred = blend.predict(df)[V].to_numpy()
    # en: z = (0.6 - 0.4) / 0.2 = 1; fr: (2 * 1 - 1) / 2 = 0.5; italy (pooled): (1 - 1) / 2 = 0.
    np.testing.assert_allclose(pred, [0.6, 0.55, 0.5])


def test_old_pickle_without_language_fields_still_predicts(tmp_path) -> None:
    """Blends saved before the per-language fields existed load with the pooled default."""
    blend = _sample_blend()
    for name in ("lang_weights", "lang_ref_stats", "lang_z_std"):
        del blend.__dict__[name]
    path = tmp_path / "old.joblib"
    blend.save(path)
    reloaded = V7Blend.load(path)
    assert reloaded.lang_weights == {}
    pd.testing.assert_frame_equal(reloaded.predict(_sample_df()), _sample_blend().predict(_sample_df()))
