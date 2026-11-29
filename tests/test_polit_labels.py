# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Synthetic unit tests for `hparis.polit_labels` (no external or contest data)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hparis.emobank_neural import DualAxisNeuralModel, WordEmbeddings, _build_concat_ridge
from hparis.polit_labels import (
    PolitRetrainer,
    bradley_terry,
    cochrane_cv,
    gennaro_ash_scores,
    load_cochrane,
    load_gennaro_ash_pairs,
    minmax_to_emobank,
    pairwise_accuracy,
    tune_weight,
)

POS, NEG = "good great happy joy", "bad awful sad grief"
HIGH, LOW = "urgent alarm shout emergency", "calm quiet gentle still"


def test_minmax_to_emobank():
    """Min-max rescaling maps the observed range onto [1, 5]."""
    out = minmax_to_emobank([2.0, 4.0, 6.0])
    np.testing.assert_allclose(out, [1.0, 3.0, 5.0])
    assert np.all(minmax_to_emobank([3.0, 3.0]) == 3.0)


def test_bradley_terry_recovers_order():
    """BT scores rank simulated items in the order of their true strengths."""
    rng = np.random.default_rng(0)
    true = np.linspace(-2, 2, 8)
    winners, losers = [], []
    for _ in range(3000):
        i, j = rng.choice(8, size=2, replace=False)
        p_i = 1.0 / (1.0 + np.exp(true[j] - true[i]))
        w, lo = (i, j) if rng.random() < p_i else (j, i)
        winners.append(f"s{w}")
        losers.append(f"s{lo}")
    bt = bradley_terry(np.array(winners), np.array(losers))
    est = bt.reindex([f"s{k}" for k in range(8)]).to_numpy()
    assert abs(est.mean()) < 1e-9
    assert spearmanr(true, est).statistic > 0.95


def test_load_cochrane_synthetic(tmp_path):
    """Text-coder averages are joined to texts and speakers and averaged over coders."""
    vids = ["2017 01 01 0", "2017 01 01 1"]
    avg = {"Video": vids}
    for t in (1, 2, 3):
        avg[f"t{t}SentAvg"] = [2.0, 8.0]
        avg[f"t{t}ActAvg"] = [7.0, np.nan if t == 3 else 3.0]
    pd.DataFrame(avg).to_csv(tmp_path / "textCoderAverages.csv", index=False)
    pd.DataFrame({"Label": ["1", "2"], "Video": vids, "englishHansard": [NEG, POS]}).to_csv(
        tmp_path / "cm_coding2.csv", index=False)
    pd.DataFrame({"ID_main": vids, "Speaker": ["A", "B"], "Date": ["2017-01-01"] * 2}).to_csv(
        tmp_path / "hansardExtractedVideoTranscripts.csv", index=False)
    df = load_cochrane(tmp_path)
    assert list(df["text"]) == [NEG, POS]
    np.testing.assert_allclose(df["V_raw"], [2.0, 8.0])
    np.testing.assert_allclose(df["A_raw"], [7.0, 3.0])
    assert list(df["speaker"]) == ["A", "B"]


def _ga_round(rnd: int) -> pd.DataFrame:
    """Two workers judging one pair; the 'emotional' sentence wins 3 of 4 answers."""
    rows = []
    for resp, (emo_ans, cog_ans) in {"r1": ("s1A", "s1B"), "r2": ("s1B", "s1B")}.items():
        rows.append({"responseid": f"{resp}{rnd}", "pair_id": "1_1", "question": "emotional",
                     "mt_answer": emo_ans, "correct_answer": "s1A", "sentence": f"{HIGH} {rnd}",
                     "check_w_a": 1, "check_w_c": 1})
        rows.append({"responseid": f"{resp}{rnd}", "pair_id": "1_1", "question": "cognitive",
                     "mt_answer": cog_ans, "correct_answer": "s1B", "sentence": f"{LOW} {rnd}",
                     "check_w_a": 1, "check_w_c": 1})
    rows.append({**rows[0], "responseid": "bad", "check_w_a": 0})  # failed attention check
    return pd.DataFrame(rows)


def test_gennaro_ash_pairs_and_scores(tmp_path):
    """Both questions become emotionality comparisons; BT and pairwise accuracy agree."""
    for rnd in (1, 2):
        _ga_round(rnd).to_csv(tmp_path / f"validation_round{rnd}.csv", index=False)
    pairs = load_gennaro_ash_pairs(tmp_path)
    assert len(pairs) == 8  # 2 rounds x 2 workers x 2 questions, attention failure dropped
    assert (pairs["winner"].str.startswith(HIGH)).sum() == 6
    ga = gennaro_ash_scores(pairs)
    assert len(ga) == 4 and ga["pair"].nunique() == 2
    score = ga.set_index("text")["A_raw"]
    assert score[f"{HIGH} 1"] > score[f"{LOW} 1"]
    assert pairwise_accuracy(pairs, score) == 0.75


def _synthetic_setup():
    """Tiny base neural-like model, EmoBank-like train set and Cochrane-like items."""
    corpus = [POS] * 20 + [NEG] * 20 + [HIGH] * 20 + [LOW] * 20
    emb = WordEmbeddings.fit_ppmi_svd(lambda: corpus, dim=4, max_vocab=50, min_count=2, window=3)
    templates = [(POS, 4.2, 3.3), (NEG, 1.8, 3.2), (HIGH, 2.7, 4.3), (LOW, 3.2, 1.9)]
    eb = pd.DataFrame([{"text": t, "V": v, "A": a} for t, v, a in templates * 15])
    members = {}
    for axis, sub in (("V", True), ("A", False)):
        pipe = _build_concat_ridge(emb, sif_a=1e-3, alpha=1.0, sublinear_tf=sub, w_sif=1.0)
        members[axis] = pipe.fit(eb["text"], eb[axis])
    base = DualAxisNeuralModel([(0.85, members["V"]), (0.15, members["V"])],
                               [(0.85, members["A"]), (0.15, members["A"])])
    rng = np.random.default_rng(1)
    coch = pd.DataFrame([{"text": f"{t} {k}", "V_raw": 2.0 * v + rng.normal(0, 0.1),
                          "A_raw": 2.0 * a + rng.normal(0, 0.1), "speaker": f"sp{k % 10}"}
                         for k in range(40) for t, v, a in [templates[k % 4]]])
    return base, eb, coch


def test_retrainer_cv_and_tuning():
    """Weight 0 reproduces the base model; tuning returns a grid value and a full report."""
    base, eb, coch = _synthetic_setup()
    rt = PolitRetrainer(base, eb, semeval=None)
    cv0 = cochrane_cv(rt, coch, "V", 0.0)
    assert cv0["oof_spearman"] > 0.8
    refit = rt.fit_axis("V", [])
    np.testing.assert_allclose(refit.predict(coch["text"]),
                               base.v_models[0][1].predict(coch["text"]), atol=1e-6)
    best, rows = tune_weight(rt, coch, "A", [0.0, 1.0], lambda w: (w, []), eb_test=eb)
    assert best in (0.0, 1.0) and len(rows) == 2
    model = rt.assemble(None, rt.fit_axis("A", [(coch["text"], minmax_to_emobank(coch["A_raw"]), 1.0)]))
    pred = model.predict(pd.Series([POS, NEG, ""]))
    assert pred.shape == (3, 2) and np.isfinite(pred).all()
    assert pred[0, 0] > pred[1, 0]


def test_retrainer_punctuation_option(tmp_path):
    """`punctuation=True` adds punctuation tokens and features to the refitted ridge only."""
    import joblib

    base, eb, coch = _synthetic_setup()
    eb = eb.copy()
    eb.loc[eb.index % 2 == 0, "text"] += " !!"
    rt = PolitRetrainer(base, eb, semeval=None, punctuation=True)
    assert rt.changed_features and rt.params["A"]["punctuation"]
    assert not PolitRetrainer(base, eb, semeval=None).changed_features
    ridge = rt.fit_axis("A", [(coch["text"], minmax_to_emobank(coch["A_raw"]), 0.5)])
    feats = ridge.named_steps["features"]
    assert "punct" in dict(feats.transformer_list)
    assert "!!" in feats.transformer_list[0][1].vocabulary_
    cv = cochrane_cv(rt, coch, "A", 0.0)  # weight 0 still refits with the new features
    assert np.isfinite(cv["oof_spearman"])
    model = rt.assemble(None, ridge)
    joblib.dump(model, tmp_path / "m.joblib")
    pred = joblib.load(tmp_path / "m.joblib").predict(pd.Series([HIGH + " !!", LOW, ""]))
    assert pred.shape == (3, 2) and np.isfinite(pred).all()
