# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Final v6 scorer: combine independent human-grounded signals into [0, 1] V/A scores.

Orchestrates per-language component scoring, z-score standardisation, combination via
`MetaStack` (EN) or `FrenchBridge` + `fr_nrc` (FR/IT), and `short_speech` post-processing.
Chosen per `docs/METHOD_V6.md` and `docs/V6_EXPERIMENTS.md` with zero contest target or
audience-reaction leakage. Instantiated by `ensemble_build.build_default`, fitted by
`ensemble_fit`, and called by `live_predict` on self-contained `models/ensemble*.joblib`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.benchmarks import LexiconScorer
from hparis.ensemble_text import (
    AXIS_NAMES,
    COLUMNS,
    ENGLISH,
    FAMILIES,
    FRENCH,
    NRC_PEAK_Z,
    PEAK_SHARE,
    PEAK_TOP_K,
    SENTENCE_END,
    _expected_top_z,
    _fit_nrc_std_eb,
    _language,
    _unbias_nrc_std,
    _within_speech_std,
    chunk_texts,
    chunked_lexicon,
    chunked_model,
    chunked_vader,
    combine_scores,
    compute_arousal_peaks,
    lexicon_peak,
    weighted_by_doc,
)
from hparis.lexicon import AXES, NRCShrinkage
from hparis.short_speech import apply_short_speech_adjustment

# Default model for training and live inference: the v6 ensemble.
ENSEMBLE_FILE = config.MODELS_DIR / "ensemble_v6.joblib"


@dataclass
class EnsembleScorer:
    """Standardise-and-combine ensemble; see module and `ensemble_text` docstrings."""

    nrc: NRCShrinkage = field(default_factory=NRCShrinkage)
    emobank_model: object = None
    warriner: LexiconScorer | None = None
    fan: LexiconScorer | None = None
    stats: dict = field(default_factory=dict)
    peak_params: dict = field(default_factory=dict)
    chunk_words: int = 50
    arousal_peaks: bool = True
    debias_peaks: bool = True
    vader: object = None
    vader_chunk_words: int = 1
    output_scale: dict = field(default_factory=dict)
    transfer: object = None
    transfer_sent: object = None
    transfer_sent_replace_en: bool = True
    family_weighting: bool = False
    drop: dict = field(default_factory=dict)
    restandardize: bool = False
    meta: object = None
    fr_nrc: object = None
    fr_nrc_weight: float = 0.25
    bridge: object = None
    bridge_other: bool = False
    intensity: object = None
    arousal_lex: object = None  # hparis.arousal_lex.ArousalLexScorer (Glasgow + NRC-AIL), English
    hansard_lex: object = None  # hparis.hansard_lex.HansardLexScorer (parliamentary polarity), English
    emobank_chunk_words: int | None = None
    arousal_teacher_mix: float = 0.0
    short_cfg: dict = field(default_factory=dict)

    def _chunked_model(self, text: pd.Series) -> pd.DataFrame:
        size = getattr(self, "emobank_chunk_words", None)
        return chunked_model(self.emobank_model, text, self.chunk_words if size is None else size)
    def _chunked_lexicon(self, scorer: LexiconScorer, text: pd.Series) -> pd.DataFrame:
        return chunked_lexicon(scorer, text, self.chunk_words)
    def _chunked_vader(self, text: pd.Series) -> pd.DataFrame:
        return chunked_vader(self.vader, text, self.vader_chunk_words)

    def required_columns(self) -> list[str]:
        """Columns to read for this ensemble: base COLUMNS plus transfer/bridge inputs."""
        # getattr guards keep compatibility with older pickled EnsembleScorer artifacts.
        transfer = getattr(self, "transfer", None)
        extra = [c for c in transfer.feature_cols if c not in COLUMNS] if transfer is not None else []
        bridge = getattr(self, "bridge", None)
        if bridge is not None:
            b_cols = getattr(bridge, "all_feature_cols", bridge.feature_cols)
            extra += [c for c in b_cols if c not in COLUMNS and c not in extra]
        return [*COLUMNS, *extra]

    def _check_transfer_columns(self, df: pd.DataFrame) -> None:
        """Fail loudly instead of silently dropping a fitted transfer component."""
        missing = [c for c in self.transfer.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"transfer needs missing columns: {missing}; call required_columns()")

    def components(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Raw component scores; NaN where a component does not apply to a speech."""
        lang = _language(df)
        text = df[config.TEXT_COL].fillna("").astype(str)
        empty = pd.DataFrame(np.nan, index=df.index, columns=config.TARGETS)
        out = {"nrc": self.nrc.predict(df), "emobank": empty.copy(),
               "warriner": empty.copy(), "fan": empty.copy()}
        en, fr = lang == "en", lang == "fr"
        if en.any():
            out["emobank"].loc[en, :] = self._chunked_model(text[en]).to_numpy()
            out["warriner"].loc[en, :] = self._chunked_lexicon(self.warriner, text[en]).to_numpy()
            if self.vader is not None:
                out["vader"] = empty.copy()
                out["vader"].loc[en, :] = self._chunked_vader(text[en]).to_numpy()
        if fr.any():
            out["fan"].loc[fr, :] = self._chunked_lexicon(self.fan, text[fr]).to_numpy()
        if self.arousal_peaks:
            out["nrc_peak"], out["lex_peak"] = compute_arousal_peaks(
                df, text, lang, self.warriner, self.fan, self.peak_params, self.debias_peaks,
            )
        transfer_sent = getattr(self, "transfer_sent", None)
        if getattr(self, "transfer", None) is not None:
            self._check_transfer_columns(df)
            tr_df = self.transfer.predict(df)
            if transfer_sent is not None and getattr(self, "transfer_sent_replace_en", True):
                tr_df = tr_df.copy()
                tr_df.loc[en, :] = np.nan
            out["transfer"] = tr_df
        if transfer_sent is not None:
            out["transfer_sent"] = empty.copy()
            if en.any():
                out["transfer_sent"].loc[en, :] = transfer_sent.predict_texts(text[en]).to_numpy()
        if getattr(self, "intensity", None) is not None:
            out["intensity"] = empty.copy()
            if en.any():
                out["intensity"].loc[en, config.TARGETS[1]] = self.intensity.predict_texts(text[en]).to_numpy()
        if getattr(self, "arousal_lex", None) is not None:
            # Human-rated arousal norms (Glasgow, NRC-AIL), sentence-level, English speeches.
            lex = self.arousal_lex.score(text[en]) if en.any() else None
            for name in ("glasgow", "nrc_ail"):
                out[name] = empty.copy()
                if lex is not None:
                    out[name].loc[en, config.TARGETS[1]] = lex[name].to_numpy()
        if getattr(self, "hansard_lex", None) is not None:
            # Parliament-specific polarity lexicon (Rheault et al. 2016): English valence only.
            out["hansard"] = empty.copy()
            if en.any():
                out["hansard"].loc[en, config.TARGETS[0]] = self.hansard_lex.score(text[en]).to_numpy()
        if getattr(self, "bridge", None) is not None:
            out["bridge"] = empty.copy()
            mask = fr | (lang == "other") if getattr(self, "bridge_other", False) else fr
            if mask.any():
                out["bridge"].loc[mask, :] = self.bridge.predict(df.loc[mask]).to_numpy()
        if getattr(self, "fr_nrc", None) is not None:
            out["fr_nrc"] = empty.copy()
            if fr.any():
                out["fr_nrc"].loc[fr, :] = self.fr_nrc.score(text[fr])[["valence", "arousal"]].to_numpy()
        return out

    def fit(self, df: pd.DataFrame) -> EnsembleScorer:
        """Fit NRC shrinkage, peak debiasing params and component mean/std on unlabeled speeches."""
        self.nrc.fit(df)
        if getattr(self, "transfer", None) is not None:
            self._check_transfer_columns(df)
            self.transfer.fit_target_scaler(df)
        self.peak_params = {}
        if self.arousal_peaks and self.debias_peaks:
            lang = _language(df)
            text = df[config.TEXT_COL].fillna("").astype(str)
            mu_s, k_s = _fit_nrc_std_eb(df)
            self.peak_params = {
                "nrc_mu_std": mu_s,
                "nrc_k_std": k_s,
                "warriner_std": _within_speech_std(self.warriner, text[lang == "en"])
                if self.warriner is not None and (lang == "en").any() else 0.0,
                "fan_std": _within_speech_std(self.fan, text[lang == "fr"])
                if self.fan is not None and (lang == "fr").any() else 0.0,
            }
        comps = self.components(df)
        self.stats = {name: {t: (float(c[t].mean()), float(c[t].std())) for t in config.TARGETS}
                      for name, c in comps.items()}
        self.stats["output"] = {t: (float(df[col].mean()), float(df[col].std()))
                                for t, (col, _) in AXES.items()}
        combined = self._combine(comps, _language(df))
        self.stats["combined"] = {t: (float(s.mean()), float(s.std())) for t, s in combined.items()}
        return self

    def _combine(
        self, comps: dict[str, pd.DataFrame], lang: pd.Series | None = None,
    ) -> dict[str, pd.Series]:
        """Combine standardised components via MetaStack (if set) or equal/family mean."""
        z_by_target = {
            t: pd.DataFrame({
                n: (c[t] - self.stats[n][t][0]) / self.stats[n][t][1]
                for n, c in comps.items()
                if n in self.stats
                and n not in set(getattr(self, "drop", {}).get(t, []))
                and np.isfinite(self.stats[n][t][1])
            })
            for t in config.TARGETS
        }
        return combine_scores(
            z_by_target, comps, lang,
            meta=getattr(self, "meta", None),
            arousal_teacher_mix=getattr(self, "arousal_teacher_mix", 0.0),
            fr_nrc_weight=getattr(self, "fr_nrc_weight", 0.0),
            family_weighting=getattr(self, "family_weighting", False),
        )

    def fit_bridge(
        self, df_en: pd.DataFrame, df_fit: pd.DataFrame,
        df_fr: pd.DataFrame | None = None, **bridge_kwargs,
    ) -> EnsembleScorer:
        """Fit the French bridge on English speeches, then refresh the combined-score stats."""
        from hparis.bridge import FrenchBridge
        self.bridge = None  # Clear any prior bridge so _combine yields the pure EN teacher.
        teacher = self._combine(self.components(df_en), _language(df_en))
        self.bridge = FrenchBridge(**bridge_kwargs).fit(df_en, teacher, df_fr=df_fr)
        combined = self._combine(self.components(df_fit), _language(df_fit))
        self.stats["combined"] = {t: (float(s.mean()), float(s.std())) for t, s in combined.items()}
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Combine standardised available components and map back to the 0-1 scale."""
        combined = self._combine(self.components(df), _language(df))
        out = {}
        for t in config.TARGETS:
            mean_z = combined[t]
            if getattr(self, "restandardize", False) and "combined" in self.stats:
                c_mu, c_sd = self.stats["combined"][t]
                mean_z = (mean_z - c_mu) / c_sd
            mu, sd = self.output_scale.get(t, self.stats["output"][t])
            out[t] = (mu + sd * mean_z).clip(0.0, 1.0)
        preds = pd.DataFrame(out, index=df.index)
        cfg = getattr(self, "short_cfg", None)
        return apply_short_speech_adjustment(preds, df, self.output_scale, **cfg) if cfg else preds

    def save(self, path=ENSEMBLE_FILE) -> None:
        """Persist the whole fitted ensemble."""
        joblib.dump(self, path)

    @staticmethod
    def load(path=ENSEMBLE_FILE) -> EnsembleScorer:
        """Load a fitted ensemble."""
        return joblib.load(path)

from hparis.ensemble_build import build_default, sample_train

__all__ = [
    "AXIS_NAMES", "COLUMNS", "ENGLISH", "ENSEMBLE_FILE", "FAMILIES", "FRENCH", "NRC_PEAK_Z",
    "PEAK_SHARE", "PEAK_TOP_K", "SENTENCE_END", "EnsembleScorer", "_expected_top_z", "_fit_nrc_std_eb",
    "_language", "_unbias_nrc_std", "_within_speech_std", "build_default", "chunk_texts", "lexicon_peak", "sample_train", "weighted_by_doc",
]
