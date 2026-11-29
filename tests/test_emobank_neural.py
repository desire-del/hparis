# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.emobank_neural` (no external or contest data)."""
import joblib
import numpy as np
import pandas as pd

from hparis.emobank_neural import (
    DualAxisNeuralModel,
    SIFVectorizer,
    WordEmbeddings,
    evaluate_model,
    run_experiments,
)


def _synthetic_corpus() -> list[str]:
    """Synthetic English-like sentences with co-occurring valence and arousal cues."""
    pos = ["good great happy joy wonderful bright peace"] * 25
    neg = ["bad awful sad grief terrible dark crisis"] * 25
    high_a = ["urgent alarm shout strike emergency bold"] * 25
    low_a = ["calm quiet gentle soft still restful"] * 25
    return pos + neg + high_a + low_a


def _synthetic_emobank(n: int = 240) -> pd.DataFrame:
    """Synthetic EmoBank-like dataframe with train/dev/test splits."""
    rng = np.random.default_rng(7)
    templates = [
        ("good great happy joy", 4.2, 3.3),
        ("bad awful sad grief", 1.8, 3.2),
        ("urgent alarm shout emergency", 2.7, 4.3),
        ("calm quiet gentle still", 3.2, 1.9),
    ]
    rows = []
    splits = ["train"] * (n - 80) + ["dev"] * 40 + ["test"] * 40
    for i in range(n):
        txt, v, a = templates[i % len(templates)]
        rows.append({
            "text": txt,
            "V": float(v + rng.normal(0.0, 0.05)),
            "A": float(a + rng.normal(0.0, 0.05)),
            "split": splits[i],
        })
    return pd.DataFrame(rows)


def _synthetic_parlasent(n: int = 40) -> pd.DataFrame:
    """Synthetic ParlaSent-like dataframe with 3-level and 6-level valence."""
    rows = []
    for i in range(n):
        if i % 2 == 0:
            rows.append({"sentence": "good great happy joy", "valence_ord": 2, "valence_6": 5.0})
        else:
            rows.append({"sentence": "bad awful sad grief", "valence_ord": 0, "valence_6": 0.0})
    return pd.DataFrame(rows)


def test_ppmi_svd_and_sif_vectorizer():
    """WordEmbeddings.fit_ppmi_svd builds L2-normalized vectors and SIF encodes texts."""
    emb = WordEmbeddings.fit_ppmi_svd(_synthetic_corpus, dim=8, max_vocab=100, min_count=2, window=3)
    assert emb.dim == 8
    assert "good" in emb.vocab
    norms = np.linalg.norm(emb.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    sif = SIFVectorizer(emb, sif_a=1e-3, remove_pc1=True, l2_normalize=True).fit(["good great", "bad awful"])
    mat = sif.transform(["good great", "unknown_xyz_token"])
    assert mat.shape == (2, 8)
    assert np.isfinite(mat).all()
    assert np.allclose(mat[1], 0.0)


def test_run_experiments_and_autonomous_serialization(tmp_path):
    """End-to-end synthetic tuning, evaluation, [0, 1] output scale, and joblib round-trip."""
    emb = WordEmbeddings.fit_ppmi_svd(_synthetic_corpus, dim=8, max_vocab=100, min_count=2, window=3)
    eb = _synthetic_emobank()
    ps = _synthetic_parlasent()

    model, report = run_experiments(emb, eb, ps)
    assert isinstance(model, DualAxisNeuralModel)
    assert set(report["test_and_parlasent"].keys()) == {
        "a_tfidf_ridge",
        "b_sif_ridge",
        "c_concat_ridge",
        "d_sif_mlp",
        "e_blend_concat_mlp",
    }

    preds = model.predict(pd.Series(["good great happy", "bad awful sad", ""]))
    assert preds.shape == (3, 2)
    assert np.isfinite(preds).all()
    assert float(preds.min()) >= 0.0 and float(preds.max()) <= 1.0
    assert preds[0, 0] > preds[1, 0]

    out_path = tmp_path / "emobank_neural.joblib"
    joblib.dump({"model": model}, out_path)
    loaded = joblib.load(out_path)["model"]
    np.testing.assert_allclose(loaded.predict(["good great", "bad awful"]), model.predict(["good great", "bad awful"]))

    ev = evaluate_model(loaded, eb[eb["split"] == "test"], ps)
    assert ev["emobank_V"]["spearman"] > 0.7
    assert ev["emobank_A"]["spearman"] > 0.7
