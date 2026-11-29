# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Human emotion labels on political speech: validation and domain-weighted training.

Two public, human-annotated political corpora (downloaded once into `data/external/`):

* Cochrane, Rheault, Godbout et al. (2022, *Political Communication*): 1,020 Canadian House
  of Commons sentences rated 0-10 by three text coders (two rounds each) for sentiment
  (-> valence) and activation (-> arousal).
* Gennaro & Ash (2022, *Economic Journal*): pairwise human judgements of which of two US
  Congress sentences is more emotional (vs. reasoned); a Bradley-Terry model fitted from
  scratch here turns them into one latent emotionality score per sentence (-> arousal-like).

`validate` measures how our English teachers (TF-IDF EmoBank teacher, `DualAxisNeuralModel`)
agree with these labels. `train` adds the Cochrane items (and optionally the Gennaro-Ash
scores) to the neural teacher's training set with a domain weight tuned by 5-fold
cross-validation on Cochrane grouped by speaker, and saves the best configuration to
`models/emobank_neural_polit.joblib`. No pretrained model is used anywhere.

`train --punctuation` refits the ridge members with expressive punctuation tokens and five
per-sentence punctuation features (`emobank.punct_tokenize`, `emobank.PunctuationFeatures`):

    python -m hparis.polit_labels --model-path models/emobank_neural_polit_punct.joblib \
        train --punctuation --reference models/emobank_neural_polit.joblib
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

from hparis import config
from hparis.emobank import load_emobank, load_semeval_vreg, rescale_to_emobank
from hparis.emobank_neural import (
    MODEL_FILE as NEURAL_FILE,
)
from hparis.emobank_neural import (
    DualAxisNeuralModel,
    SIFVectorizer,
    _build_concat_ridge,
    _fit_axis,
    evaluate_model,
)

EXTERNAL = config.ROOT / "data" / "external"
COCHRANE_DIR = EXTERNAL / "cochrane_emotion" / "extracted"
GA_DIR = EXTERNAL / "gennaro_ash" / "extracted"
POLIT_FILE = config.MODELS_DIR / "emobank_neural_polit.joblib"
AXES = ("V", "A")
N_FOLDS = 5
# Extra training items: (texts, targets on EmoBank 1-5 scale, per-item sample weight).
Extras = list[tuple[pd.Series, np.ndarray, float]]


# ---------------------------------------------------------------------------
# Label construction
# ---------------------------------------------------------------------------

def load_cochrane(directory: Path = COCHRANE_DIR) -> pd.DataFrame:
    """Cochrane et al. text-coder labels: one row per sentence.

    `V_raw` / `A_raw` are the means over the three text coders of their two-round averages
    of sentiment / activation (0-10). The text is `englishHansard`, i.e. exactly what the
    text coders read; `speaker` and `date` come from the video transcript list.
    """
    directory = Path(directory)
    avg = pd.read_csv(directory / "textCoderAverages.csv")
    texts = pd.read_csv(directory / "cm_coding2.csv", encoding="utf-8-sig")[["Video", "englishHansard"]]
    meta = pd.read_csv(directory / "hansardExtractedVideoTranscripts.csv", encoding="utf-8-sig")
    df = avg.merge(texts, on="Video").merge(
        meta[["ID_main", "Speaker", "Date"]], left_on="Video", right_on="ID_main"
    )
    sent = df[[f"t{i}SentAvg" for i in (1, 2, 3)]].to_numpy(dtype=float)
    act = df[[f"t{i}ActAvg" for i in (1, 2, 3)]].to_numpy(dtype=float)
    out = pd.DataFrame({
        "item": df["Video"].astype(str),
        "text": df["englishHansard"].astype(str).str.strip(),
        "V_raw": np.nanmean(sent, axis=1),
        "A_raw": np.nanmean(act, axis=1),
        "speaker": df["Speaker"].astype(str),
        "date": df["Date"].astype(str),
    })
    return out.dropna(subset=["text", "V_raw", "A_raw"]).reset_index(drop=True)


def minmax_to_emobank(values: pd.Series | np.ndarray) -> np.ndarray:
    """Min-max rescale `values` on their own observed range to EmoBank's 1-5 scale."""
    arr = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi - lo <= 1e-12:
        return np.full_like(arr, 3.0)
    return 1.0 + 4.0 * (arr - lo) / (hi - lo)


def bradley_terry(
    winners: np.ndarray, losers: np.ndarray, *, prior: float = 1.0,
    max_iter: int = 2_000, tol: float = 1e-9,
) -> pd.Series:
    """Latent strength (log scale, centred) per item from pairwise wins, by MM iterations.

    Hunter's (2004) minorise-maximise update `p_i = W_i / sum_j n_ij / (p_i + p_j)`, with a
    Bayesian smoothing of `prior` virtual win and `prior` virtual loss of every item against
    a fixed reference of strength 1, so items with few or only one-sided comparisons stay
    finite and shrink towards the mean.
    """
    w = pd.Series(winners).astype(str).to_numpy()
    lo = pd.Series(losers).astype(str).to_numpy()
    items, codes = np.unique(np.concatenate([w, lo]), return_inverse=True)
    wi, li = codes[: len(w)], codes[len(w):]
    n = len(items)
    wins = np.bincount(wi, minlength=n).astype(float) + prior
    p = np.ones(n)
    for _ in range(max_iter):
        inv = 1.0 / (p[wi] + p[li])
        denom = np.bincount(wi, weights=inv, minlength=n) + np.bincount(li, weights=inv, minlength=n)
        denom += 2.0 * prior / (p + 1.0)  # virtual win + loss against the reference (p = 1)
        new = wins / denom
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    score = np.log(p)
    return pd.Series(score - score.mean(), index=items, name="bt_score")


def load_gennaro_ash_pairs(directory: Path = GA_DIR) -> pd.DataFrame:
    """Gennaro-Ash crowd judgements as `(pair, question, winner, loser)` rows on emotionality.

    Each worker saw a sentence pair (the authors' "emotional" sentence A and "cognitive"
    sentence B) and answered two questions: which is more emotional, which is more
    cognitive. On the emotion-vs-reason axis both answers are evidence: A wins if it is
    picked as more emotional, and again if B is picked as more cognitive (and vice versa).
    Rounds 1 and 2 are pooled (the consolidated file is a subset of them); workers who
    failed an attention check and unanswered questions are dropped.
    """
    directory = Path(directory)
    frames = []
    for rnd in (1, 2):
        d = pd.read_csv(directory / f"validation_round{rnd}.csv")
        d = d[(d["check_w_a"] == 1) & (d["check_w_c"] == 1) & d["mt_answer"].notna()].copy()
        d["round"] = rnd
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["sentence"] = d["sentence"].astype(str).str.split().str.join(" ")
    # Within one (round, pair) the "emotional" row carries sentence A, the "cognitive" row B.
    sent = d.pivot_table(index=["round", "pair_id"], columns="question", values="sentence",
                         aggfunc="first").dropna()
    d = d.join(sent.rename(columns={"emotional": "A", "cognitive": "B"}), on=["round", "pair_id"])
    d = d.dropna(subset=["A", "B"])
    # Emotional question: agreement means A is more emotional. Cognitive question: agreement
    # means B is more cognitive, hence A again more emotional on the emotion-reason axis.
    a_wins = (d["mt_answer"] == d["correct_answer"]).to_numpy()
    return pd.DataFrame({
        "pair": (d["round"].astype(str) + "_" + d["pair_id"].astype(str)).to_numpy(),
        "question": d["question"].to_numpy(),
        "winner": np.where(a_wins, d["A"], d["B"]),
        "loser": np.where(a_wins, d["B"], d["A"]),
    })


def gennaro_ash_scores(pairs: pd.DataFrame, *, prior: float = 1.0) -> pd.DataFrame:
    """One row per sentence: Bradley-Terry emotionality (`A_raw`), pair id, comparisons."""
    bt = bradley_terry(pairs["winner"].to_numpy(), pairs["loser"].to_numpy(), prior=prior)
    pair_of = pd.concat([pairs[["winner", "pair"]].set_axis(["text", "pair"], axis=1),
                         pairs[["loser", "pair"]].set_axis(["text", "pair"], axis=1)])
    pair_of = pair_of.drop_duplicates("text").set_index("text")["pair"]
    n_cmp = pd.concat([pairs["winner"], pairs["loser"]]).value_counts()
    return pd.DataFrame({"text": bt.index, "A_raw": bt.to_numpy(),
                         "pair": pair_of.reindex(bt.index).to_numpy(),
                         "n_comparisons": n_cmp.reindex(bt.index).to_numpy()})


def pairwise_accuracy(pairs: pd.DataFrame, score_of: pd.Series) -> float:
    """Share of human judgements where the model scores the human winner higher (ties = 0.5)."""
    w = score_of.reindex(pairs["winner"]).to_numpy(dtype=float)
    lo = score_of.reindex(pairs["loser"]).to_numpy(dtype=float)
    ok = ~(np.isnan(w) | np.isnan(lo))
    return round(float(np.mean((w[ok] > lo[ok]) + 0.5 * (w[ok] == lo[ok]))), 4)


# ---------------------------------------------------------------------------
# Metrics and teachers
# ---------------------------------------------------------------------------

def corr(y_true, y_pred) -> dict[str, float]:
    """Pearson and Spearman correlations (rounded to 4 decimals)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "pearson": round(float(pearsonr(y_true, y_pred).statistic), 4),
        "spearman": round(float(spearmanr(y_true, y_pred).statistic), 4),
    }


def load_neural(path: Path = NEURAL_FILE) -> DualAxisNeuralModel:
    """Load a saved `DualAxisNeuralModel` (bare object or `{"model": ...}` bundle)."""
    bundle = joblib.load(path)
    return bundle["model"] if isinstance(bundle, dict) else bundle


def validation_table(teachers: dict[str, object], datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pearson/Spearman of each teacher against each human political label.

    `datasets` maps a name to a frame with `text` and at least one of `V_raw`, `A_raw`;
    each teacher exposes `.predict(texts) -> (n, 2)` with columns `[V, A]`.
    """
    rows = []
    for t_name, model in teachers.items():
        for d_name, df in datasets.items():
            pred = np.asarray(model.predict(df["text"]), dtype=float)
            for k, axis in enumerate(AXES):
                col = f"{axis}_raw"
                if col in df:
                    rows.append({"teacher": t_name, "dataset": d_name, "label": col, "n": len(df),
                                 **corr(df[col], pred[:, k])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Domain-weighted retraining of the neural teacher
# ---------------------------------------------------------------------------

def _concat_params(pipe) -> dict:
    """Hyper-parameters of a fitted `_build_concat_ridge` pipeline (to rebuild it unfitted)."""
    feats = pipe.named_steps["features"]
    parts = dict(feats.transformer_list)
    sif: SIFVectorizer = parts["sif"]
    return {
        "emb": sif.embeddings, "sif_a": sif.sif_a, "alpha": pipe.named_steps["ridge"].alpha,
        "sublinear_tf": parts["words"].sublinear_tf, "w_sif": feats.transformer_weights["sif"],
        "punctuation": "punct" in parts,
    }


class PolitRetrainer:
    """Refit the concat-ridge members of a `DualAxisNeuralModel` with extra political items.

    The base model is `w_c * concat_ridge + (1 - w_c) * sif_mlp` per axis. Only the ridge
    member is refitted, on EmoBank train+dev (plus SemEval V-reg for valence, as in the base
    model) and the extra items with a per-item sample weight; the MLP member is kept as is.
    `punctuation` (None keeps the base setting) switches the refitted ridge members to the
    punctuation-aware feature set of `_build_concat_ridge`.
    """

    def __init__(self, base: DualAxisNeuralModel, eb_train: pd.DataFrame,
                 semeval: pd.DataFrame | None = None, *, punctuation: bool | None = None):
        self.base = base
        self.eb_train = eb_train.reset_index(drop=True)
        self.semeval = semeval
        self.params = {"V": _concat_params(base.v_models[0][1]),
                       "A": _concat_params(base.a_models[0][1])}
        # True when the refitted ridge differs from the base one even without extra items.
        self.changed_features = False
        if punctuation is not None:
            for params in self.params.values():
                self.changed_features |= params["punctuation"] != bool(punctuation)
                params["punctuation"] = bool(punctuation)

    def _base_data(self, axis: str) -> tuple[pd.Series, np.ndarray]:
        texts, y = self.eb_train["text"], self.eb_train[axis].to_numpy(dtype=float)
        if axis == "V" and self.semeval is not None and len(self.semeval):
            sv = rescale_to_emobank(self.semeval["V_raw"], self.eb_train["V"])
            texts = pd.concat([texts, self.semeval["text"]], ignore_index=True)
            y = np.concatenate([y, sv])
        return texts, y

    def fit_axis(self, axis: str, extras: Extras):
        """Fit the concat ridge of `axis` on base data + `extras` [(texts, y_1_5, weight)]."""
        texts, y = self._base_data(axis)
        weights = [np.ones(len(y))]
        all_texts, all_y = [texts], [y]
        for ex_texts, ex_y, w in extras:
            if w > 0 and len(ex_y):
                all_texts.append(pd.Series(ex_texts).reset_index(drop=True))
                all_y.append(np.asarray(ex_y, dtype=float))
                weights.append(np.full(len(ex_y), float(w)))
        pipe = _build_concat_ridge(**self.params[axis])
        return _fit_axis(pipe, pd.concat(all_texts, ignore_index=True), np.concatenate(all_y),
                         sample_weight=np.concatenate(weights))

    def assemble(self, v_ridge=None, a_ridge=None, metadata: dict | None = None) -> DualAxisNeuralModel:
        """New model with the given ridge members (None keeps the base one) and the base MLPs."""
        def swap(models, ridge):
            (w_c, old), *rest = models
            return [(w_c, old if ridge is None else ridge), *rest]
        return DualAxisNeuralModel(swap(self.base.v_models, v_ridge), swap(self.base.a_models, a_ridge),
                                   scale_to_01=self.base.scale_to_01, metadata=metadata or {})

    def predict_axis(self, axis: str, ridge, texts: pd.Series) -> np.ndarray:
        """Blend prediction (1-5 scale) of one axis with a refitted ridge member."""
        models = self.base.v_models if axis == "V" else self.base.a_models
        (w_c, _), *rest = models
        total = w_c + sum(w for w, _ in rest)
        out = w_c * np.asarray(ridge.predict(texts), dtype=float)
        for w, m in rest:
            out += w * np.asarray(m.predict(texts), dtype=float)
        return out / total


def _ridge_of(model: DualAxisNeuralModel, axis: str):
    """Concat-ridge member (first blend member) of one axis."""
    return (model.v_models if axis == "V" else model.a_models)[0][1]


def cochrane_cv(
    retrainer: PolitRetrainer, coch: pd.DataFrame, axis: str, weight: float,
    *, other_extras: Extras | None = None,
    n_folds: int = N_FOLDS, seed: int = config.SEED,
) -> dict:
    """Grouped (by speaker) k-fold CV on Cochrane for one axis and one domain weight.

    Each fold refits the ridge member on base data + the Cochrane training folds (weight
    `weight`) + `other_extras`; returns pooled out-of-fold and per-fold correlations.
    """
    y_raw = coch[f"{axis}_raw"].to_numpy(dtype=float)
    oof = np.full(len(coch), np.nan)
    fold_sp = []
    no_extra = (weight <= 0 and all(w <= 0 for *_, w in (other_extras or []))
                and not retrainer.changed_features)
    gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in gkf.split(coch, groups=coch["speaker"]):
        if no_extra:  # nothing fold-dependent to learn: the base ridge member is the model
            ridge = _ridge_of(retrainer.base, axis)
        else:  # labels rescaled on the training folds' own range only
            extras = [(coch["text"].iloc[tr], minmax_to_emobank(y_raw[tr]), weight),
                      *(other_extras or [])]
            ridge = retrainer.fit_axis(axis, extras)
        oof[te] = retrainer.predict_axis(axis, ridge, coch["text"].iloc[te])
        fold_sp.append(float(spearmanr(y_raw[te], oof[te]).statistic))
    return {"axis": axis, "weight": weight, **{f"oof_{k}": v for k, v in corr(y_raw, oof).items()},
            "fold_spearman_mean": round(float(np.mean(fold_sp)), 4),
            "fold_spearman_std": round(float(np.std(fold_sp)), 4)}



def tune_weight(
    retrainer: PolitRetrainer, coch: pd.DataFrame, axis: str, grid: list[float],
    configure, *, eb_test: pd.DataFrame, max_drop: float = 0.01, label: str = "cochrane",
) -> tuple[float, list[dict]]:
    """Grid over one domain weight: Cochrane CV and EmoBank test of the full refit.

    `configure(w) -> (cochrane_weight, other_extras)` maps a grid value to the training
    setup. Picks the value with the best mean fold Spearman on Cochrane whose EmoBank test
    Pearson drops by at most `max_drop` versus the base model (the first value otherwise).
    """
    k = AXES.index(axis)
    base_test = corr(eb_test[axis], retrainer.base.predict_1_5(eb_test["text"])[:, k])["pearson"]
    y_all = minmax_to_emobank(coch[f"{axis}_raw"])
    rows = []
    for w in grid:
        t0 = time.perf_counter()
        coch_w, extras = configure(w)
        cv = cochrane_cv(retrainer, coch, axis, coch_w, other_extras=extras)
        full = retrainer.fit_axis(axis, [(coch["text"], y_all, coch_w), *extras])
        test = corr(eb_test[axis], retrainer.predict_axis(axis, full, eb_test["text"]))
        rows.append({**cv, "label": label, "grid_weight": w, "cochrane_weight": coch_w,
                     "emobank_test": test, "emobank_test_base_pearson": base_test,
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    ok = [r for r in rows if base_test - r["emobank_test"]["pearson"] <= max_drop]
    best = max(ok, key=lambda r: r["fold_spearman_mean"]) if ok else rows[0]
    return best["grid_weight"], rows


def ga_cv(
    retrainer: PolitRetrainer, ga: pd.DataFrame, pairs: pd.DataFrame, ga_weight: float,
    fixed: Extras, *, n_folds: int = N_FOLDS, seed: int = config.SEED,
) -> dict:
    """Arousal CV on Gennaro-Ash grouped by sentence pair (the BT scores are within-pair).

    Each fold refits the arousal ridge on base data + `fixed` extras + the Gennaro-Ash
    training folds (weight `ga_weight`); reports pairwise accuracy of the out-of-fold
    predictions on the held-out human judgements and their correlation with the BT score.
    """
    y_eb = None
    oof = np.full(len(ga), np.nan)
    gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in gkf.split(ga, groups=ga["pair"]):
        if ga_weight > 0:
            y_eb = rescale_to_emobank(ga["A_raw"].iloc[tr], retrainer.eb_train["A"])
            ridge = retrainer.fit_axis("A", [*fixed, (ga["text"].iloc[tr], y_eb, ga_weight)])
        else:
            ridge = (retrainer.fit_axis("A", fixed) if fixed or retrainer.changed_features
                     else _ridge_of(retrainer.base, "A"))
        oof[te] = retrainer.predict_axis("A", ridge, ga["text"].iloc[te])
        if ga_weight <= 0:  # the model does not depend on the fold: one pass is enough
            oof = retrainer.predict_axis("A", ridge, ga["text"])
            break
    return {"ga_weight": ga_weight,
            "pairwise_accuracy": pairwise_accuracy(pairs, pd.Series(oof, index=ga["text"])),
            **{f"bt_{k}": v for k, v in corr(ga["A_raw"], oof).items()}}


def _teachers() -> dict[str, object]:
    """The two English teachers: TF-IDF EmoBank (no SemEval) and the neural model."""
    from hparis.emobank import fit_text_model

    tfidf, _ = fit_text_model(use_semeval=False)
    return {"tfidf_emobank": tfidf, "neural_emobank": load_neural()}


def run_validation() -> dict:
    """Table A: teachers vs Cochrane (V, A) and Gennaro-Ash (A, plus pairwise accuracy)."""
    coch = load_cochrane()
    pairs = load_gennaro_ash_pairs()
    ga = gennaro_ash_scores(pairs)
    teachers = _teachers()
    table = validation_table(teachers, {"cochrane": coch, "gennaro_ash": ga})
    acc = {name: pairwise_accuracy(pairs, pd.Series(
        np.asarray(m.predict(ga["text"]))[:, 1], index=ga["text"])) for name, m in teachers.items()}
    # Reference: agreement of each judgement with the majority of its own pair (human ceiling).
    share = pairs.groupby("pair")["winner"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    return {
        "cochrane": {"n": len(coch), "speakers": int(coch["speaker"].nunique()),
                     "V_A_pearson": round(float(np.corrcoef(coch["V_raw"], coch["A_raw"])[0, 1]), 4)},
        "gennaro_ash": {"sentences": len(ga), "pairs": int(ga["pair"].nunique()),
                        "judgements": len(pairs),
                        "majority_agreement": round(float(share.mean()), 4)},
        "table": table.to_dict("records"),
        "ga_pairwise_accuracy": acc,
    }


def run_training(
    v_grid: list[float], a_grid: list[float], ga_grid: list[float], *,
    punctuation: bool = False, reference: Path | None = None,
) -> tuple[DualAxisNeuralModel, dict]:
    """Table B: tune Cochrane (and Gennaro-Ash) domain weights, refit and evaluate.

    `punctuation=True` refits the ridge members with the punctuation-aware feature set;
    `reference` (e.g. the plain polit model) is evaluated alongside on the same benchmarks.
    """
    from hparis.benchmarks import load_parlasent

    base = load_neural()
    eb = load_emobank()
    eb_train = eb[eb["split"].isin(["train", "dev"])].reset_index(drop=True)
    eb_test = eb[eb["split"] == "test"].reset_index(drop=True)
    retrainer = PolitRetrainer(base, eb_train, load_semeval_vreg(), punctuation=punctuation)
    coch = load_cochrane()
    pairs = load_gennaro_ash_pairs()
    ga = gennaro_ash_scores(pairs)
    ga_y = rescale_to_emobank(ga["A_raw"], eb_train["A"])

    w_v, rows_v = tune_weight(retrainer, coch, "V", v_grid, lambda w: (w, []), eb_test=eb_test)
    w_a, rows_a = tune_weight(retrainer, coch, "A", a_grid, lambda w: (w, []), eb_test=eb_test)
    w_ga, rows_ga = tune_weight(retrainer, coch, "A", ga_grid,
                                lambda w: (w_a, [(ga["text"], ga_y, w)]),
                                eb_test=eb_test, label="gennaro_ash")
    y_v = minmax_to_emobank(coch["V_raw"])
    y_a = minmax_to_emobank(coch["A_raw"])
    coch_a = [(coch["text"], y_a, w_a)]
    ga_rows = [ga_cv(retrainer, ga, pairs, w, coch_a) for w in sorted({0.0, w_ga})]

    v_ridge = retrainer.fit_axis("V", [(coch["text"], y_v, w_v)])
    a_ridge = retrainer.fit_axis("A", [*coch_a, (ga["text"], ga_y, w_ga)])
    report = {"chosen": {"cochrane_weight_V": w_v, "cochrane_weight_A": w_a,
                         "gennaro_ash_weight_A": w_ga},
              "punctuation": punctuation,
              "grid_V": rows_v, "grid_A": rows_a, "grid_gennaro_ash": rows_ga,
              "gennaro_ash_cv": ga_rows}
    model = retrainer.assemble(v_ridge, a_ridge, metadata={"polit_report": report})
    ps = load_parlasent()
    report["final"] = {"polit": evaluate_model(model, eb_test, ps),
                       "base": evaluate_model(base, eb_test, ps)}
    if reference is not None and Path(reference).exists():
        report["final"]["reference"] = evaluate_model(load_neural(reference), eb_test, ps)
    return model, report


def main() -> None:
    """CLI: `validate` (table A), `train` (table B + save), `benchmark` (10k speeches)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    tr = sub.add_parser("train")
    tr.add_argument("--v-grid", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
    tr.add_argument("--a-grid", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
    tr.add_argument("--ga-grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    tr.add_argument("--punctuation", action="store_true",
                    help="punctuation tokens + 5 punctuation features in the ridge members")
    tr.add_argument("--reference", type=Path, default=None,
                    help="saved model evaluated alongside (e.g. the plain polit model)")
    bm = sub.add_parser("benchmark")
    bm.add_argument("--nrows", type=int, default=10_000)
    p.add_argument("--model-path", type=Path, default=POLIT_FILE,
                   help="model saved by `train` / timed by `benchmark`")
    p.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    args = p.parse_args()

    if args.cmd == "validate":
        report = run_validation()
    elif args.cmd == "train":
        model, report = run_training(args.v_grid, args.a_grid, args.ga_grid,
                                     punctuation=args.punctuation, reference=args.reference)
        Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "report": report}, args.model_path)
        print(f"saved -> {args.model_path}")
    else:
        from hparis.emobank_neural import benchmark_10k_speeches

        report = benchmark_10k_speeches(model_path=args.model_path, n_speeches=args.nrows)
    text = json.dumps(report, indent=2, default=float)
    print(text)
    if args.out is not None:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    from hparis.polit_labels import main as package_main

    package_main()
