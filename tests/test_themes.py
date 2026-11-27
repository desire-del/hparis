# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.themes, purely on synthetic in-memory data."""
import numpy as np
import pandas as pd
import pytest

from hparis import config
from hparis.themes import (
    MIN_SPEECHES,
    aggregate,
    assign_themes,
    compile_patterns,
    excess_emotion,
    load_themes,
    trend_table,
)

VALENCE, AROUSAL = config.TARGETS


def _synthetic_long(n_per_cell: int = 24) -> pd.DataFrame:
    """Build a balanced long table across 2 parliaments, 3 themes and 6 years."""
    rows = []
    years_by_theme = {
        "Immigration": list(range(2015, 2021)),
        "Europe": list(range(2015, 2021)),
        "Short": [2018, 2019, 2020],
    }
    parliaments = ["assemblee", "uk_commons"]
    parl_shift = {"assemblee": -0.04, "uk_commons": 0.04}
    theme_shift = {"Immigration": 0.03, "Europe": -0.02, "Short": 0.0}
    slope_v = {"Immigration": -0.015, "Europe": 0.010, "Short": 0.0}
    slope_a = {"Immigration": 0.020, "Europe": 0.005, "Short": 0.0}

    for theme, years in years_by_theme.items():
        for year in years:
            dt = year - 2015
            for idx in range(n_per_cell):
                parl = parliaments[idx % 2]
                rows.append({
                    "theme": theme,
                    "parliament": parl,
                    "year": year,
                    VALENCE: 0.50 + parl_shift[parl] + theme_shift[theme] + slope_v[theme] * dt,
                    AROUSAL: 0.45 + parl_shift[parl] + theme_shift[theme] + slope_a[theme] * dt,
                })
    return pd.DataFrame(rows)


def test_load_themes_reads_xlsx_and_skips_polysemous(tmp_path):
    """load_themes strips numeric prefixes, lowercases terms and drops polysemous rows."""
    pytest.importorskip("openpyxl")
    sheet = pd.DataFrame([
        ["Header 0", "", "", "", "", ""],
        ["Header 1", "", "", "", "", ""],
        ["Header 2", "FR", "EN", "IT", "Note", "Polysemique"],
        [1, " Climat ", "Climate", "Clima", None, None],
        [2, "carbone", "carbon", "carbonio", None, None],
        [3, "vert", "green", "verde", None, "oui"],
    ])
    xlsx_path = tmp_path / "themes.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="01 Climat", header=False, index=False)

    loaded = load_themes(xlsx_path)
    assert list(loaded) == ["Climat"]
    assert loaded["Climat"]["fr"] == ["carbone", "climat"]
    assert loaded["Climat"]["en"] == ["carbon", "climate"]
    assert loaded["Climat"]["it"] == ["carbonio", "clima"]


def test_compile_patterns_whole_word_and_case_insensitive():
    """Compiled patterns match whole words case-insensitively and omit empty languages."""
    themes = {
        "Tax": {"en": ["tax", "budget"], "fr": []},
        "Climate": {"en": ["carbon"], "fr": ["carbone"]},
    }
    patterns = compile_patterns(themes)
    assert "fr" not in patterns["Tax"]
    assert patterns["Tax"]["en"].search("The TAX bill passed") is not None
    assert patterns["Tax"]["en"].search("Taxation reform") is None
    assert patterns["Climate"]["fr"].search("Taxe CARBONE") is not None


def test_assign_themes_respects_language_and_handles_missing_text():
    """Speeches match only their own language patterns, allow multi-label and handle NaN."""
    themes = {
        "Budget": {"en": ["budget"], "fr": ["impot"]},
        "Climate": {"en": ["climate"], "fr": ["climat"]},
    }
    patterns = compile_patterns(themes)
    texts = pd.Series(
        ["Budget and climate bill", "Le budget ne suffit pas", "L'impot et le climat", None],
        index=[10, 20, 30, 40],
    )
    langs = pd.Series(["en", "fr", "fr", "en"], index=texts.index)

    mat = assign_themes(texts, langs, patterns)
    assert list(mat.columns) == ["Budget", "Climate"]
    assert list(mat.index) == [10, 20, 30, 40]
    assert bool(mat.loc[10, "Budget"]) and bool(mat.loc[10, "Climate"])
    assert not bool(mat.loc[20, "Budget"]) and not bool(mat.loc[20, "Climate"])
    assert bool(mat.loc[30, "Budget"]) and bool(mat.loc[30, "Climate"])
    assert not bool(mat.loc[40, "Budget"]) and not bool(mat.loc[40, "Climate"])


def test_excess_emotion_removes_theme_and_parliament_fixed_effects():
    """Pure theme + parliament additive effects yield zero residuals after OLS."""
    long = pd.DataFrame({
        "theme": ["A", "A", "B", "B"] * 5,
        "parliament": ["p1", "p2", "p1", "p2"] * 5,
        VALENCE: [0.50, 0.60, 0.40, 0.50] * 5,
    })
    resid = excess_emotion(long, VALENCE)
    np.testing.assert_allclose(resid, 0.0, atol=1e-12)


def test_aggregate_filters_small_cells_and_nests_keys():
    """aggregate omits cells below MIN_SPEECHES and returns nested parliament/theme/year dicts."""
    big = _synthetic_long(n_per_cell=MIN_SPEECHES * 2)
    small = pd.DataFrame({
        "theme": ["Rare"] * 5,
        "parliament": ["senat"] * 5,
        "year": [2020] * 5,
        VALENCE: [0.5] * 5,
        AROUSAL: [0.5] * 5,
    })
    long = pd.concat([big, small], ignore_index=True)

    agg = aggregate(long)
    assert "senat" not in agg
    cell = agg["assemblee"]["Immigration"][2015]
    assert set(cell) == {"valence", "arousal", "excess_valence", "excess_arousal", "n"}
    assert cell["n"] == MIN_SPEECHES


def test_trend_table_estimates_decade_slopes_and_sorts_descending():
    """trend_table computes slope per decade, drops themes with < 5 years and sorts descending."""
    long = _synthetic_long(n_per_cell=MIN_SPEECHES)
    table = trend_table(long, AROUSAL)

    assert list(table.columns) == ["theme", "slope_per_decade", "years", "speeches"]
    assert list(table["theme"]) == ["Immigration", "Europe"]
    slopes = table.set_index("theme")["slope_per_decade"]
    assert slopes["Immigration"] == pytest.approx(0.20, abs=1e-6)
    assert slopes["Europe"] == pytest.approx(0.05, abs=1e-6)
    assert table.loc[table["theme"] == "Immigration", "years"].item() == 6
    assert table.loc[table["theme"] == "Immigration", "speeches"].item() == 6 * MIN_SPEECHES
