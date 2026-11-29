# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""HMVAT command line (docs/HMVAT.md).

    python scripts/hmvat.py prepare                   # cache: features, targets, tokens (once)
    python scripts/hmvat.py smoke                     # tiny end-to-end run of T1..T5
    python scripts/hmvat.py train --variant T3        # T3 run also yields T1 / T2 (phases)
    python scripts/hmvat.py train --variant T5 --set train.seed=7 --set train.steps_affect=800
    python scripts/hmvat.py ensemble --runs models/hmvat/T5_a models/hmvat/T5_b --name T6
    python scripts/hmvat.py submit --run models/hmvat/T6 --method robust --reference team
    python scripts/hmvat.py baselines                 # same diagnostics for M1 / xview / textlex
    python scripts/hmvat.py emobank --run models/hmvat/T5_s42 --split dev   # text branch only
    python scripts/hmvat.py report                    # reports/hmvat_results.md

Prints and saves aggregates only, never text. Nothing is fitted on the test speeches.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from hparis import config as pconfig
from hparis.data import load
from hparis.hmvat import calibrate as cal
from hparis.hmvat.config import REPORTS_DIR, RUNS_DIR, load_config
from hparis.hmvat.evaluate import stability, test_report
from hparis.validity import RESERVED

T0 = time.perf_counter()
TARGETS = pconfig.TARGETS
REF_FILES = {"m1": "m1_affect_20261128_1531.csv", "xview": "rank_xview_20261128_1850.csv",
             "textlex": "textlex_20261128_1235.csv"}


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.0f}s] {msg}", flush=True)


def test_frame() -> pd.DataFrame:
    cols = ["id", "source", "log_n_words", "is_formula", "nrc_V_mean", "nrc_A_mean",
            "nrc_no_hit", *[c for c in RESERVED if c != "parenthesis_density"]]
    return load(pconfig.TEST_PREP, columns=cols)


def references(test: pd.DataFrame) -> dict:
    """Reading-only references (never used for training or selection inside HMVAT)."""
    refs = {"nrc": test[["nrc_V_mean", "nrc_A_mean"]].to_numpy(float)}
    keep = pconfig.SUBMISSIONS_DIR / "keep"
    for k, f in REF_FILES.items():
        p = keep / f
        if p.exists():
            d = pd.read_csv(p).set_index("id").loc[test["id"]]
            refs[k] = d[TARGETS].to_numpy(float)
    p = pconfig.DATA_PROCESSED / "affect_v2_raw.parquet"
    if p.exists():
        d = pd.read_parquet(p).set_index("id").loc[test["id"]]
        refs["m1_intensity"] = np.c_[d["V"].to_numpy(), d["I_hat"].to_numpy()]
    return refs


def append_result(row: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "results.jsonl", "a") as f:
        f.write(json.dumps(row, default=float) + "\n")


def predict_and_report(run: Path, tag: str, score: str, test, refs, rows=None,
                       device: str = "cpu", extra: dict | None = None) -> np.ndarray:
    from hparis.hmvat.data import SplitData
    from hparis.hmvat.infer import predict
    from hparis.hmvat.train import load_model

    model, cfg, meta = load_model(run / f"ckpt_{tag}.pt", device)
    te = SplitData("te", cfg.text.enabled)
    res = predict(model, meta, te, cfg.text.chunk_len, rows=rows, device=device, score=score)
    s = res["s"]
    np.save(run / f"scores_{tag}.npy", s)
    sub = test if rows is None else test.iloc[rows].reset_index(drop=True)
    rsub = {k: (v if rows is None else v[rows]) for k, v in refs.items()}
    rep = test_report(s, sub, rsub)
    val_file = run / f"val_{tag if tag != 'final' else 'affect'}.json"
    val = json.loads(val_file.read_text()) if val_file.exists() else {}
    row = {"run": run.name, "variant": cfg.variant, "tag": tag, "score": score,
           "seed": cfg.train.seed, "text": cfg.text.enabled, "n_test": len(s),
           "pair_acc_V": val.get("pair_acc_V"), "pair_acc_A": val.get("pair_acc_A"),
           "xview_r2_family": val.get("xview_r2_family"), **rep, **(extra or {})}
    append_result(row)
    log(f"{run.name}/{tag} ({score}): " + json.dumps({k: v for k, v in row.items()
                                                       if not isinstance(v, dict)}))
    return s


def cmd_prepare(args) -> None:
    from hparis.hmvat.data import prepare

    prepare(load_config("T5", overrides=args.set), log=log)


def cmd_train(args) -> None:
    from hparis.hmvat.train import Trainer

    cfg = load_config(args.variant, overrides=args.set)
    name = args.name or f"{args.variant}_s{cfg.train.seed}_{datetime.now():%m%d_%H%M}"
    run = RUNS_DIR / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    t = time.perf_counter()
    Trainer(cfg, run, log).fit()
    minutes = round((time.perf_counter() - t) / 60, 1)
    test = test_frame()
    rows = None
    if args.test_rows:
        rows = np.sort(np.random.default_rng(0).choice(len(test), args.test_rows, False))
    refs = references(test)
    extra = {"train_min": minutes}
    s = predict_and_report(run, "final", cfg.score, test, refs, rows, cfg.train.device, extra)
    # nested ablations: the phases of one run (T1 = after ssl, T2 = after xview)
    if args.nested and (run / "ckpt_ssl.pt").exists() and cfg.score == "heads":
        predict_and_report(run, "ssl", "mfm_impute", test, refs, rows, cfg.train.device,
                           {"nested_as": "T1"})
        if (run / "ckpt_xview.pt").exists() and cfg.train.steps_affect > 0:
            predict_and_report(run, "xview", "heads", test, refs, rows, cfg.train.device,
                               {"nested_as": "T2"})
    if args.robustness:
        robustness(run, s, rows, cfg.train.device)


def robustness(run: Path, s_full: np.ndarray | None = None, rows=None, device: str = "cpu",
               n: int = 50000) -> dict:
    """Correlation of the scores with one view removed vs the full input (V, A)."""
    from hparis.hmvat.data import SplitData
    from hparis.hmvat.infer import predict
    from hparis.hmvat.train import load_model

    model, cfg, meta = load_model(run / "ckpt_final.pt", device)
    te = SplitData("te", cfg.text.enabled)
    sub = rows if rows is not None else np.sort(
        np.random.default_rng(1).choice(te.n, min(n, te.n), False))
    if s_full is None:
        s_full = np.load(run / "scores_final.npy")
    full = s_full if rows is not None else s_full[sub]
    rob = {}
    for drop in ("text", "features", "glove", "rhet", "random20"):
        if drop in ("text", "features") and not cfg.text.enabled:
            continue
        d = predict(model, meta, te, cfg.text.chunk_len, rows=sub, device=device, drop=drop)["s"]
        rob[drop] = [round(float(np.corrcoef(full[:, a], d[:, a])[0, 1]), 3) for a in range(2)]
    (run / "robustness.json").write_text(json.dumps(rob))
    log(f"view-drop robustness (corr with full input, V / A): {rob}")
    return rob


def cmd_robustness(args) -> None:
    robustness(Path(args.run), n=args.rows)


def cmd_smoke(args) -> None:
    """End-to-end check on a small subset: every variant trains a few steps and predicts."""
    from hparis.hmvat.train import Trainer

    test = test_frame()
    rows = np.sort(np.random.default_rng(0).choice(len(test), 3000, False))
    refs = references(test)
    for v in args.variants:
        cfg = load_config(v, overrides=["train.train_sample=3000", "train.val_sample=600",
                                        "train.batch=64", "train.steps_ssl=4",
                                        "train.steps_xview=4", "train.steps_affect=4",
                                        "train.log_every=2", "train.eval_every=3",
                                        "train.ckpt_every=1000", *args.set])
        run = RUNS_DIR / f"smoke_{v}"
        Trainer(cfg, run, log).fit()
        predict_and_report(run, "final", cfg.score, test, refs, rows, cfg.train.device,
                           {"smoke": True})
    log("smoke test passed")


def cmd_baselines(args) -> None:
    """Same diagnostics for the existing scored models (comparison rows, variant = ref)."""
    test = test_frame()
    refs = references(test)
    for name in ("m1", "xview", "textlex", "nrc"):
        if name not in refs:
            continue
        rep = test_report(refs[name], test, {k: v for k, v in refs.items() if k != name})
        append_result({"run": f"ref_{name}", "variant": "ref", "tag": "existing", **rep})
        log(f"ref_{name}: " + json.dumps({k: v for k, v in rep.items()
                                          if not isinstance(v, dict)}))


def emobank_data(split: str, n_cols: int):
    """EmoBank sentences as a text-only split (no provided column: features all missing)."""
    from types import SimpleNamespace

    from hparis.hmvat import tokenize as tk
    from hparis.hmvat.config import CACHE_DIR

    eb = pd.read_csv(pconfig.ROOT / "data" / "external" / "emobank" / "emobank.csv")
    eb = eb[eb["split"] == split].reset_index(drop=True)
    vocab, vmeta = tk.load_vocab(CACHE_DIR / "vocab.json")
    raw, off = tk.encode_flat(tk.Tokenizer(vmeta["backend"], vmeta["encoding"]),
                              eb["text"].tolist())
    n = len(eb)
    data = SimpleNamespace(
        x=np.full((n, n_cols), np.nan, np.float32), src=np.zeros(n, np.int8),
        fam=np.full((n, 6), np.nan, np.float32), rel=np.zeros((n, 2), np.float32),
        dupw=np.ones(n, np.float32), nuis=np.zeros((n, 3), np.float32), text=True,
        tok=tk.to_compact(raw, vocab), off=off, ntok=np.diff(off), rows=np.arange(n), n=n)
    return eb, data


def cmd_emobank(args) -> None:
    """Zero-shot test of the TEXT branch on EmoBank human ratings (evaluation only: EmoBank
    is never used for training or tuning). Text-only path = all feature tokens dropped,
    in-distribution only for runs trained with feature-view dropout (T5)."""
    from scipy.stats import spearmanr

    from hparis.hmvat.infer import predict
    from hparis.hmvat.train import load_model

    run = Path(args.run)
    model, cfg, meta = load_model(run / f"ckpt_{args.tag}.pt")
    if not cfg.text.enabled:
        raise SystemExit("EmoBank has no provided columns: only text variants can be tested")
    eb, data = emobank_data(args.split, len(meta["cols"]))
    s = predict(model, meta, data, cfg.text.chunk_len, drop="features")["s"]
    row = {"run": run.name, "tag": args.tag, "variant": cfg.variant, "emobank": args.split,
           "n": len(eb), "text_only_trained": "cons" in cfg.objectives
           and cfg.loss.feat_view_dropout > 0,
           "emo_spearman_V": round(float(spearmanr(s[:, 0], eb["V"]).statistic), 3),
           "emo_spearman_A": round(float(spearmanr(s[:, 1], eb["A"]).statistic), 3),
           "emo_spearman_A_vs_V": round(float(spearmanr(s[:, 1], eb["V"]).statistic), 3)}
    append_result(row)
    log(json.dumps(row))


def cmd_ensemble(args) -> None:
    """T6: harmonise the scales of several runs (robust z) and average them, per axis."""
    runs = [Path(r) for r in args.runs]
    scores = [np.load(r / f"scores_{args.tag}.npy") for r in runs]
    ens = np.column_stack([cal.harmonize([s[:, a] for s in scores]) for a in range(2)])
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "scores_final.npy", ens)
    (out / "members.json").write_text(json.dumps([r.name for r in runs]))
    test = test_frame()
    rep = test_report(ens, test, references(test))
    row = {"run": args.name, "variant": "T6", "tag": "final", "members": [r.name for r in runs],
           **stability(scores), **rep}
    append_result(row)
    log(json.dumps({k: v for k, v in row.items() if not isinstance(v, dict)}))


def cmd_submit(args) -> None:
    run = Path(args.run)
    s = np.load(run / f"scores_{args.tag}.npy")
    test = test_frame()
    assert len(s) == len(test), "scores must cover the whole test set"
    template = pd.read_csv(pconfig.SUBMISSION_TEMPLATE, usecols=["id"])
    assert (template["id"].to_numpy() == test["id"].to_numpy()).all(), "ids differ"
    custom = [tuple(args.custom[:2]), tuple(args.custom[2:])] if args.custom else None
    y = cal.calibrate(s, args.method, args.reference, custom, test_df=test)
    sub = template.copy()
    sub[TARGETS[0]], sub[TARGETS[1]] = y[:, 0], y[:, 1]
    assert np.isfinite(sub[TARGETS].to_numpy()).all()
    name = args.name or run.name
    path = pconfig.SUBMISSIONS_DIR / f"hmvat_{name}_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(path, index=False)
    log(f"-> {path.relative_to(pconfig.ROOT)}: V {y[:, 0].mean():.4f} +- {y[:, 0].std():.4f}, "
        f"A {y[:, 1].mean():.4f} +- {y[:, 1].std():.4f} ({args.method}, {args.reference})")


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    fmt = [" | ".join(str(c) for c in df.columns),
           " | ".join("---" for _ in df.columns)]
    fmt += [" | ".join("" if pd.isna(v) else str(v) for v in row)
            for row in df.itertuples(index=False)]
    return "\n".join(f"| {line} |" for line in fmt)


def cmd_report(args) -> None:
    rows = [json.loads(x) for x in (REPORTS_DIR / "results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not r.get("smoke")]
    test_rows = [r for r in rows if "emobank" not in r]
    emo_rows = [r for r in rows if "emobank" in r]
    keys = ["run", "tag", "variant", "nested_as", "pair_acc_V", "pair_acc_A", "V_corr_m1",
            "V_corr_xview", "V_corr_nrc", "V_auc_any_bal", "A_corr_m1", "A_corr_m1_intensity",
            "A_corr_xview", "A_corr_nrc", "A_auc_any_bal", "corr_V_A", "V_corr_len",
            "A_corr_len", "V_seed_corr", "A_seed_corr", "train_min"]
    df = pd.DataFrame([{k: r.get(k) for k in keys} for r in test_rows]).dropna(axis=1,
                                                                               how="all")
    md = ["# HMVAT results (label-free diagnostics, NOT leaderboard estimates)", "",
          ("Generated by `python scripts/hmvat.py report` from `reports/hmvat/results.jsonl`. "
           "Read with docs/HMVAT.md section 8: `corr_m1` / `corr_xview` are reading-only "
           "references (scored files), `auc_any_bal` is the chamber-reaction proxy (arousal "
           "only)."), "", "## Test set (372,812 speeches, features only)", "", md_table(df)]
    if emo_rows:
        ek = ["run", "tag", "variant", "emobank", "n", "text_only_trained", "emo_spearman_V",
              "emo_spearman_A", "emo_spearman_A_vs_V"]
        md += ["", "## EmoBank zero-shot (text branch only, evaluation only)", "",
               md_table(pd.DataFrame([{k: r.get(k) for k in ek} for r in emo_rows]))]
    (pconfig.ROOT / "reports" / "hmvat_results.md").write_text("\n".join(md) + "\n")
    print(df.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "train", "smoke", "baselines", "emobank", "robustness", "ensemble",
                 "submit", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--set", action="append", default=[], help="override, e.g. train.batch=128")
        if name == "train":
            sp.add_argument("--variant", default="T3")
            sp.add_argument("--name")
            sp.add_argument("--test-rows", type=int, default=0, help="debug: score a subset")
            sp.add_argument("--no-nested", dest="nested", action="store_false")
            sp.add_argument("--robustness", action="store_true")
        if name == "smoke":
            sp.add_argument("--variants", nargs="+", default=["T1", "T2", "T3", "T4", "T5"])
        if name == "robustness":
            sp.add_argument("--run", required=True)
            sp.add_argument("--rows", type=int, default=20000)
        if name == "emobank":
            sp.add_argument("--run", required=True)
            sp.add_argument("--tag", default="final")
            sp.add_argument("--split", default="dev", choices=["dev", "test"],
                            help="dev for choices; test ONCE per final candidate")
        if name == "ensemble":
            sp.add_argument("--runs", nargs="+", required=True)
            sp.add_argument("--tag", default="final")
            sp.add_argument("--name", default="T6")
        if name == "submit":
            sp.add_argument("--run", required=True)
            sp.add_argument("--tag", default="final")
            sp.add_argument("--method", default="robust", choices=["affine", "robust", "quantile"])
            sp.add_argument("--reference", default="team", choices=["team", "nrc", "custom"])
            sp.add_argument("--custom", type=float, nargs=4, help="V_mean V_std A_mean A_std")
            sp.add_argument("--name")
    args = p.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
