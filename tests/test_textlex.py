# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests for hparis.textlex, on a small synthetic corpus (never the real files)."""
import numpy as np
import pandas as pd

from hparis import config
from hparis.textlex import cross_fit_predict, name_like_tokens

POS, NEG, NEUTRAL = ["excellent", "merci", "bravo"], ["honte", "scandale", "mauvais"], [
    "texte", "article", "commission", "loi", "projet", "vote"]


def corpus(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Fake speeches whose NRC mean follows their positive / negative words."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        tone = rng.choice([-1, 1])
        words = list(rng.choice(POS if tone > 0 else NEG, 2)) + list(rng.choice(NEUTRAL, 4))
        words.insert(2, "Dupont")  # a name present in every speech, always capitalised
        hits = int(rng.integers(0, 6))
        rows.append({
            config.TEXT_COL: " ".join(words) + f" numero{i}",
            "source": "senat" if i % 2 else "assemblee",
            "lang": "fr",
            "nrc_n_hits": hits,
            "nrc_no_hit": int(hits == 0),
            "nrc_hit_count_log": np.log1p(hits),
            "nrc_V_mean": 0.5 if hits == 0 else 0.55 + 0.15 * tone + rng.normal(0, 0.02),
            "nrc_V_std": 0.1, "nrc_A_mean": 0.5 if hits == 0 else 0.45 + rng.normal(0, 0.02),
            "nrc_A_std": 0.1,
        })
    return pd.DataFrame(rows)


def test_name_like_tokens_finds_capitalised_names_only():
    df = corpus()
    names = name_like_tokens(df[config.TEXT_COL], min_count=5)
    assert "dupont" in names and not names & set(POS + NEG + NEUTRAL)


def test_cross_fit_learns_valence_without_seeing_the_row():
    df = corpus()
    pred = cross_fit_predict(df, n_folds=3, alpha=1.0, min_df=2, min_name_count=5)
    v = pred[config.TARGETS[0]]
    assert pred.notna().all().all() and list(pred.columns) == config.TARGETS
    labelled = df["nrc_no_hit"] == 0
    assert np.corrcoef(v[labelled], df.loc[labelled, "nrc_V_mean"])[0, 1] > 0.9
    # speeches without any NRC word still get a score from their words
    no_hit = ~labelled
    tone = df.loc[no_hit, config.TEXT_COL].str.contains("|".join(POS)).map({True: 1, False: -1})
    assert np.corrcoef(v[no_hit], tone)[0, 1] > 0.9
