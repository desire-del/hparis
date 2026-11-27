# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Evaluate our scorers against public human annotations (no label of the contest used).

References (public research resources, gitignored under data/external/):
- ParlaSent EN (Mochtak et al. 2024): 5,200 UK parliament sentences, 6-level sentiment,
  two annotators + reconciliation. Our only human reference *in the parliamentary domain*.
  Sentiment polarity is used as an ordinal proxy of valence (no arousal annotation).
- EmoBank test split (Buechel & Hahn 2017): valence and arousal, 1-5.
- Word norms used as raw-text lexicon scorers: Warriner et al. 2013 (EN, 13,915 words)
  and FAN, Monnier & Syssau 2014 (FR, 1,031 words). Both rated by humans, 1-9 scale.

Lexicon scoring is a plain mean over matched surface forms: no lemmatiser (a pretrained
one would be forbidden), so coverage is reported next to every score.

    python -m hparis.benchmarks parlasent      # Spearman on ParlaSent (valence)
    python -m hparis.benchmarks emobank        # Warriner on EmoBank test
    python -m hparis.benchmarks french --name sample_x_test   # FAN on French speeches
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis import config

EXTERNAL = config.ROOT / "data" / "external"
WARRINER_FILE = EXTERNAL / "warriner" / "Ratings_Warriner_et_al.csv"
FAN_FILE = EXTERNAL / "fan" / "FAN_Monnier_Syssau_2014.xlsx"
PARLASENT_FILES = [EXTERNAL / "parlasent" / "ParlaSent_EN.jsonl",
                   EXTERNAL / "parlasent" / "ParlaSent_EN_test.jsonl"]

# ParlaSent 6-level schema, from most negative to most positive (dataset README).
PARLASENT_ORDER = ["Negative", "M_Negative", "N_Neutral", "P_Neutral", "M_Positive", "Positive"]
PARLASENT_3 = {"Negative": 0, "Neutral": 1, "Positive": 2}
WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)
NEUTRAL_1_9 = 5.0  # midpoint used when a text has no matched word


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (letters, inner apostrophes and hyphens kept)."""
    return WORD_RE.findall(str(text).lower())


class LexiconScorer:
    """Mean human rating of the words of a text that appear in a word-norm table."""

    def __init__(self, norms: pd.DataFrame, name: str):
        """`norms`: index = word (lower case), columns = valence, arousal."""
        self.name = name
        self.norms = {axis: norms[axis].to_dict() for axis in ("valence", "arousal")}

    def score(self, texts: pd.Series) -> pd.DataFrame:
        """valence, arousal (NEUTRAL_1_9 if nothing matched) and coverage per text."""
        rows = []
        for text in texts.fillna(""):
            tokens = tokenize(text)
            hits = [t for t in tokens if t in self.norms["valence"]]
            row = {axis: float(np.mean([table[t] for t in hits])) if hits else NEUTRAL_1_9
                   for axis, table in self.norms.items()}
            row["coverage"] = len(hits) / max(len(tokens), 1)
            rows.append(row)
        return pd.DataFrame(rows, index=texts.index)


def load_warriner(path=WARRINER_FILE) -> LexiconScorer:
    """Warriner et al. 2013 norms (overall means, 1-9)."""
    df = pd.read_csv(path, index_col=0)
    norms = df.set_index(df["Word"].str.lower())[["V.Mean.Sum", "A.Mean.Sum"]]
    norms.columns = ["valence", "arousal"]
    return LexiconScorer(norms[~norms.index.duplicated()], "warriner")


def load_fan(path=FAN_FILE) -> LexiconScorer:
    """FAN norms: column 0 = French word, 4 = valence mean, 6 = arousal mean (all raters).

    The sheet has three header rows (dimension, rater group, statistic).
    """
    raw = pd.read_excel(path, header=None, skiprows=3)
    norms = pd.DataFrame({"valence": pd.to_numeric(raw[4], errors="coerce").to_numpy(),
                          "arousal": pd.to_numeric(raw[6], errors="coerce").to_numpy()},
                         index=raw[0].astype(str).str.strip().str.lower())
    norms = norms.dropna()
    return LexiconScorer(norms[~norms.index.duplicated()], "fan")


def load_parlasent(paths=PARLASENT_FILES) -> pd.DataFrame:
    """English ParlaSent sentences with ordinal valence labels.

    `valence_ord` (0..2) comes from the 3-level `label` present in every file.
    `valence_6` (0..5) comes from the 6-level `reconciliation`, present in the train file only.
    """
    df = pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)
    df["valence_ord"] = df["label"].map(PARLASENT_3)
    six = df["reconciliation"] if "reconciliation" in df else pd.Series(np.nan, index=df.index)
    df["valence_6"] = six.map({lab: i for i, lab in enumerate(PARLASENT_ORDER)})
    return df.dropna(subset=["valence_ord", "sentence"]).reset_index(drop=True)


def spearman(a, b) -> float:
    """Spearman correlation (nan-safe)."""
    return float(spearmanr(a, b, nan_policy="omit").statistic)


def zscore(x: pd.Series) -> pd.Series:
    """Standardised series, used to average scorers on different scales."""
    return (x - x.mean()) / x.std()


def parlasent_report() -> pd.DataFrame:
    """Spearman of each scorer with the human ParlaSent valence (6 levels)."""
    import joblib

    from hparis.emobank import MODEL_FILE, predict_targets

    ps = load_parlasent()
    emo = predict_targets(joblib.load(MODEL_FILE)["model"], ps["sentence"])[config.TARGETS[0]]
    war = load_warriner().score(ps["sentence"])
    combo = (zscore(emo) + zscore(war["valence"])) / 2
    rows = [("emobank_tfidf", emo, 1.0), ("warriner_lexicon", war["valence"],
            float((war["coverage"] > 0).mean())), ("mean_z(emobank, warriner)", combo, 1.0)]
    six = ps["valence_6"].notna()
    return pd.DataFrame([{"scorer": n, "rho_3_levels": spearman(s, ps["valence_ord"]),
                          "rho_6_levels": spearman(s[six], ps.loc[six, "valence_6"]),
                          "share_scored": cov, "n": len(ps), "n_6": int(six.sum())}
                         for n, s, cov in rows])


def main() -> None:
    """CLI: parlasent | emobank | french."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("parlasent")
    sub.add_parser("emobank")
    fr = sub.add_parser("french")
    fr.add_argument("--name", default="sample_x_test")
    args = p.parse_args()

    if args.cmd == "parlasent":
        ps = load_parlasent()
        print(f"ParlaSent EN: {len(ps)} sentences, label distribution "
              f"{ps.valence_ord.value_counts().sort_index().to_dict()}")
        print(parlasent_report().round(3).to_string(index=False))
    elif args.cmd == "emobank":
        from hparis.emobank import load_emobank

        test = load_emobank().query("split == 'test'")
        war = load_warriner().score(test["text"])
        print(f"Warriner on EmoBank test (n={len(test)}): "
              f"valence rho={spearman(war['valence'], test['V']):.3f}, "
              f"arousal rho={spearman(war['arousal'], test['A']):.3f}, "
              f"texts with >=1 match={(war['coverage'] > 0).mean():.2f}")
    else:
        from hparis.data import load

        df = load(args.name, columns=["source", config.TEXT_COL, "nrc_V_mean", "nrc_A_mean"])
        df = df[df["source"].isin(["assemblee", "senat"])]
        fan = load_fan()
        scores = fan.score(df[config.TEXT_COL])
        print(f"FAN: {len(fan.norms['valence'])} words; French speeches: {len(df)}; "
              f"mean coverage {scores['coverage'].mean():.3f}; "
              f">=1 match {(scores['coverage'] > 0).mean():.2f}")
        for axis, col in (("valence", "nrc_V_mean"), ("arousal", "nrc_A_mean")):
            print(f"  rho(FAN {axis}, provided {col}) = {spearman(scores[axis], df[col]):.3f}")


if __name__ == "__main__":
    main()
