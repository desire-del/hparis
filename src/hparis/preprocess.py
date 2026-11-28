# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""First, label-free preprocessing, driven by the data audit (docs/RAPPORT_AUDIT.md).

Nothing is removed and no provided value is changed: columns are only *added*.

1. `add_meta`: `year` (always readable), strict `date_parsed` + `date_valid` (6 dates have
   month "00"), `lang` from the parliament, `source="italia"` for the Italian file.
2. `add_default_flags`: when the lexicon finds no qualifying word, the organisers store a
   neutral-looking 0.5. Each `DEFAULT_RULES` entry flags rows where that 0.5 is a fallback
   (the condition comes from the features dictionary). `mask_defaults` turns those
   fallbacks into NaN for models that handle missing values.
   - *exact* rules: condition and value are computed on the same (English) text, so the
     condition alone proves the fallback; `check_default_rules` fails on any exception.
   - *cross-text* rules ("!" / "?"): the condition is read on the source-language text but
     the value on the English translation, which sometimes adds a "?" (French and Italian
     rows only). A row is flagged only if the value is also 0.5; real measurements stay
     unflagged and are counted by `check_default_rules`.
3. `add_text_keys`: normalised text, number of copies, and `is_formula` for texts repeated
   >= FORMULA_MIN_COPIES times (procedural formulas, whose lexical score is mostly noise).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from hparis import config

LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en",
        "italia": "it"}
FORMULA_MIN_COPIES = 100
DEFAULT_VALUE = 0.5

_NRC_STATS = ["mean", "min", "max", "median", "q10", "q90"]


def nrc_hits(df: pd.DataFrame) -> pd.Series:
    """Number of words found in the NRC lexicon (the column stores ln(1 + count))."""
    return np.round(np.expm1(df["nrc_hit_count_log"])).astype("int32")


Condition = Callable[[pd.DataFrame], pd.Series]

# flag name -> (condition for the 0.5 fallback, columns, exact rule?)
DEFAULT_RULES: dict[str, tuple[Condition, list[str], bool]] = {
    "nrc_no_hit": (
        lambda df: nrc_hits(df) == 0,
        [f"nrc_{axis}_{stat}" for axis in "VAD" for stat in _NRC_STATS],
        True,
    ),
    "ctx_no_negative_word": (  # no NRC word with V < 0.40
        lambda df: df["nrc_V_fraction_below_040"] == 0,
        ["ctx_arousal_mean_negative"],
        True,
    ),
    "ctx_no_positive_word": (  # no NRC word with V > 0.60
        lambda df: df["nrc_V_fraction_above_060"] == 0,
        ["ctx_arousal_mean_positive"],
        True,
    ),
    "ctx_no_negation_scope": (  # no NRC word in the 4 tokens after a negation
        lambda df: df["ctx_negation_scope_hit_fraction"] == 0,
        ["ctx_negation_scope_valence_mean", "ctx_negation_scope_arousal_mean"],
        True,
    ),
    "ctx_no_exclamation": (  # no "!" in the source text
        lambda df: df["exclamation_present"] == 0,
        ["ctx_before_exclamation_arousal_mean"],
        False,
    ),
    "ctx_no_question": (  # no "?" in the source text
        lambda df: df["question_present"] == 0,
        ["ctx_after_question_valence_mean"],
        False,
    ),
}


def _is_fallback(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return (df[cols] == DEFAULT_VALUE).all(axis=1)


def add_meta(df: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Add `year`, `date_parsed`, `date_valid` and `lang` (and `source` if missing)."""
    if "source" not in df.columns:
        if source is None:
            raise ValueError("no `source` column: pass source=... (e.g. 'italia')")
        df = df.assign(source=source)
    date = df["date"].astype("string")
    parsed = pd.to_datetime(date, format="%Y-%m-%d", errors="coerce")
    return df.assign(
        year=pd.to_numeric(date.str[:4], errors="coerce").astype("Int16"),
        date_parsed=parsed,
        date_valid=parsed.notna(),
        lang=df["source"].map(LANG).astype("string"),
    )


def add_default_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add `nrc_n_hits` and one 0/1 flag per DEFAULT_RULES entry. Values are untouched."""
    flags = {}
    for name, (cond, cols, exact) in DEFAULT_RULES.items():
        flag = cond(df) if exact else cond(df) & _is_fallback(df, cols)
        flags[name] = flag.astype("int8")
    return df.assign(nrc_n_hits=nrc_hits(df), **flags)


def check_default_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Per rule: share of flagged rows and rows where the condition holds but the value is
    a real measurement. Raises if an exact rule has any such exception."""
    rows = {}
    for name, (cond, cols, exact) in DEFAULT_RULES.items():
        exceptions = int((cond(df) & ~_is_fallback(df, cols)).sum())
        if exact and exceptions:
            raise AssertionError(f"exact rule {name}: {exceptions} rows are not "
                                 f"{DEFAULT_VALUE} in {cols}")
        if not (df.loc[df[name] == 1, cols] == DEFAULT_VALUE).all().all():
            raise AssertionError(f"rule {name}: a flagged value is not {DEFAULT_VALUE}")
        rows[name] = {"flagged": float(df[name].mean()), "exceptions": exceptions}
    return pd.DataFrame(rows).T


def mask_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` where the flagged fallbacks are NaN (needs `add_default_flags` first)."""
    out = df.copy()
    for name, (_, cols, _) in DEFAULT_RULES.items():
        out.loc[out[name] == 1, cols] = np.nan
    return out


def normalise_text(text: pd.Series) -> pd.Series:
    """Lowercase, punctuation -> space, trimmed: same rule as the data audit."""
    return (text.astype("string").str.lower()
            .str.replace(r"[^\w]+", " ", regex=True).str.strip())


def add_text_keys(frames: list[pd.DataFrame],
                  min_copies: int = FORMULA_MIN_COPIES) -> list[pd.DataFrame]:
    """Add `text_norm`, `n_copies`, `n_copies_norm` and `is_formula`.

    Copies are counted over all `frames` together (e.g. train + test): no label is used,
    and a text repeated across files is still the same formula.
    """
    text = config.TEXT_COL
    norms = [normalise_text(df[text]) for df in frames]
    exact = pd.concat([df[text] for df in frames]).value_counts()
    loose = pd.concat(norms).value_counts()
    out = []
    for df, norm in zip(frames, norms):
        n_exact = df[text].map(exact).astype("int32")
        out.append(df.assign(
            text_norm=norm,
            n_copies=n_exact,
            n_copies_norm=norm.map(loose).astype("int32"),
            is_formula=(n_exact >= min_copies).astype("int8"),
        ))
    return out
