# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Column name lists and fidelity-screened presets for NRC/CTX feature reproduction.

Defines `NRC_COLS`, `CTX_COLS`, and length-free presets (`r95_36` = `NRC_R95_NOQ90_COLS`,
`r95_41` = `NRC_R95_CLEAN_COLS`; `docs/FEATURE_TRANSFER.md`). Excluding order-statistic
extrema (`min`/`max`) and `_q90` keeps `rho(arousal, speech length) < 0.30`.
Imported by `features_repro.py` and `transfer.py`.
"""
from __future__ import annotations

NEGATIONS = frozenset({
    "no", "not", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor",
    "cannot", "without", "hardly", "scarcely", "barely",
})
INTENSIFIERS = frozenset({
    "very", "extremely", "highly", "deeply", "strongly", "totally", "completely",
    "absolutely", "really", "truly", "so", "too", "quite", "particularly", "especially",
    "utterly", "entirely", "greatly", "heavily", "severely", "seriously", "hugely",
    "enormously", "immensely", "incredibly", "remarkably", "profoundly", "vastly",
    "tremendously", "extraordinarily", "fundamentally", "dramatically", "significantly",
    "substantially", "overwhelmingly", "deep", "fully", "wholly", "thoroughly",
    "exceptionally", "exceedingly", "awfully", "terribly", "intensely", "urgently",
    "desperately", "far", "much",
})

_AXIS_STATS = (
    "mean", "std", "min", "max", "median", "q10", "q90",
    "fraction_below_040", "fraction_above_060", "mean_abs_neutral",
)
NRC_COLS: list[str] = ["nrc_hit_count_log", "nrc_word_coverage"] + [
    f"nrc_{ax}_{stat}" for ax in ("V", "A", "D") for stat in _AXIS_STATS
]
CTX_COLS: list[str] = [
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    "ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction",
    "ctx_high_arousal_fraction", "ctx_valence_std_high_arousal",
    "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
    "ctx_valence_abs_neutral_q90", "ctx_arousal_abs_neutral_q90",
    "ctx_lexical_emotional_magnitude_mean",
    "ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
    "ctx_emotional_run_mean", "ctx_emotional_run_max",
    "ctx_emotional_word_density_first_third", "ctx_emotional_word_density_last_third",
    "ctx_emotional_first_last_gap",
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_positive_fraction",
    "ctx_negation_scope_negative_fraction", "ctx_negation_scope_valence_mean",
    "ctx_negation_scope_arousal_mean",
    "ctx_intensifier_scope_hit_fraction", "ctx_intensifier_scope_magnitude_mean",
    "ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean",
    "ctx_mixed_valence_local_fraction",
]
NRC_CTX_NOLEN_COLS: list[str] = [
    c for c in NRC_COLS + CTX_COLS if c not in ("nrc_hit_count_log", "nrc_word_coverage")
]
# 48 length-free columns with Pearson r >= 0.95 on EN speeches (NRC VAD v2.1 full)
NRC_R95_COLS: list[str] = [
    *[c for c in NRC_COLS if c not in ("nrc_hit_count_log", "nrc_word_coverage")],
    *CTX_COLS[:13],
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_positive_fraction",
    "ctx_negation_scope_negative_fraction",
    "ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean",
]
_LENGTH_EXTREMA = frozenset({
    "nrc_V_min", "nrc_V_max", "nrc_A_min", "nrc_A_max",
    "nrc_D_min", "nrc_D_max", "ctx_valence_std_high_arousal",
})
# 41 faithful columns excluding the 7 order-statistic / conditional-std length proxies
NRC_R95_CLEAN_COLS: list[str] = [c for c in NRC_R95_COLS if c not in _LENGTH_EXTREMA]
# 36 faithful columns also excluding *_q90 upper-tail order statistics (keeps ens rho(A, len) < 0.30)
NRC_R95_NOQ90_COLS: list[str] = [c for c in NRC_R95_CLEAN_COLS if not c.endswith("_q90")]
NRC_R75_COLS: list[str] = [
    "nrc_V_mean", "nrc_V_std", "nrc_V_min", "nrc_V_max", "nrc_V_q90", "nrc_V_fraction_below_040",
    "nrc_A_mean", "nrc_A_min", "nrc_A_max", "nrc_A_fraction_above_060",
    "nrc_D_mean", "nrc_D_std", "nrc_D_min", "nrc_D_max", "nrc_D_q90",
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    "ctx_extreme_negative_fraction", "ctx_high_arousal_fraction",
    "ctx_valence_std_high_arousal", "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
    "ctx_valence_abs_neutral_q90", "ctx_negation_scope_hit_fraction",
    "ctx_negation_scope_negative_fraction", "ctx_before_exclamation_arousal_mean",
    "ctx_after_question_valence_mean",
]
NRC_21_COLS: list[str] = [c for c in NRC_R75_COLS if not c.endswith(("_min", "_max"))]
